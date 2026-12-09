"""Compare the completed prime-5 enclosure to frozen sources and update the eight-state table."""
from fractions import Fraction as F
from unittest.mock import patch

import check_eighth_p5 as prior_grid
from certify_odd_prime import digest, save
from check_odd_prime import rational, read
from compare_eighth_richer_p3 import FOURIER, SEAL_PIN, point_comparison
from eighth_richer_p5 import COMPARE, CONFIG, FIT, OUT, PIN, RICHER
from spectral_audit.heat_and_hecke import budget, exp_negative, trace_inputs, weighted_checks


def signature(table, coefficients, primary, direct_hash):
    entries = []
    for column, prime in enumerate(table['prime_order']):
        source = table['state_eight_coefficient_certificates'][column]
        cert = read(source['path'])
        assert digest(source['path']) == source['sha256'] and (source['prime'],cert['state'],cert['prime']) == (prime,8,prime)
        assert cert.get('trial_hash',cert.get('candidate_hash')) == PIN
        assert cert.get('witness_hash',cert.get('projection_source')) == digest(COMPARE)
        assert F(cert['squared_leakage_upper']) == F(read(COMPARE)['richer']['squared_leakage_upper'])
        bounds = table['coefficient_intervals'][7][column]
        assert bounds == cert['coefficient_interval']
        lo, hi = map(F,bounds)
        entries.append(dict(prime=prime,interval=bounds,width=str(hi-lo),sign='+' if lo>0 else '-' if hi<0 else 'undetermined',
                            certificate=source,frozen_fourier=coefficients[prime-1],
                            comparison=point_comparison(F(coefficients[prime-1]),(lo,hi))))
    assert [e['prime'] for e in entries] == [2,3,5]
    return dict(state=8,eigenvalue=table['eigenvalue_intervals'][7],candidate_hash=PIN,witness_hash=digest(COMPARE),
                normalization='T_p = (u(pz) + sum_b u((z+b)/p)) / sqrt(p), c_1=1',
                fourier_seal_hash=SEAL_PIN,fourier_result=primary,fourier_vector_hash=direct_hash,entries=entries)


def compare():
    cert_path = OUT/'certificate.json'
    cert = read(cert_path)
    assert (cert['state'],cert['prime']) == (8,5)
    assert cert['verifier_hash'] == digest('check_eighth_richer_p5.py')
    assert cert['trial_hash'] == digest(FIT) == PIN and cert['witness_hash'] == digest(COMPARE)
    assert cert['area_and_moments_hash'] == digest(OUT/'area_and_moments.json') and cert['config_hash'] == digest(CONFIG)
    assert len(cert['patch_hashes']) == 86 and all(digest(OUT/p)==h for p,h in cert['patch_hashes'].items())
    ref = cert['refinement']
    assert ref['cell'] == 'p5_10' and len(ref['subpatch_hashes']) == 8
    assert all(digest(OUT/p) == h for p,h in ref['subpatch_hashes'].items())
    oldtable = RICHER/'prime3'/'eight_state_summary.json'
    table = read(oldtable)
    row, index = 7, table['prime_order'].index(5)
    previous = table['state_eight_coefficient_certificates'][index]
    old = read(previous['path'])
    assert digest(previous['path']) == previous['sha256'] and (old['state'],old['prime']) == (8,5)
    assert old['coefficient_interval'] == table['coefficient_intervals'][row][index]
    assert table['eigenvalue_intervals'][row] == read(COMPARE)['richer']['eigenvalue_interval']
    outer, exact = (list(map(F,cert[key])) for key in ('coefficient_interval','coefficient_exact'))
    lo, hi = outer
    a, b = map(F,old['coefficient_interval'])
    center = sum(map(F,cert['expectation_hull']))/2
    seal_path = FOURIER/'seal.json'
    assert digest(seal_path) == SEAL_PIN
    seal = read(seal_path)
    assert all(digest(FOURIER/k)==v for k,v in seal['files'].items())
    assert seal['primary'] == 'direct_160_48'
    primary, = [r for r in read(FOURIER/'direct.json') if r['id'] == seal['primary']]
    coef = primary['estimate']['coefficients']
    assert primary['n'] == len(coef) == 48 and primary['bits'] == 160 and F(coef[0]) == 1
    value, legacy = F(coef[4]), table['eighth_fourier_holdout']['coefficients'][index]
    geometry = read(CONFIG)['geometry']
    old_cover = read('results_eighth_p5/coverage.json')
    assert all(old_cover[k] == v for k,v in geometry.items())
    patches = geometry['patches']
    bounds = {}
    for p in patches:
        record = read(OUT/'x'/(p['name']+'.json'))
        bounds[p['name']] = tuple(rational(record[k]) for k in ('lower','upper'))
    bounds[ref['cell']] = tuple(map(F,ref['refined_bounds']))
    with patch.multiple(prior_grid,CANDIDATE=FIT,OUT=OUT):
        diagnostics = prior_grid.independent_checks(patches,bounds,float(center))
    report_path = OUT/'comparison.json'
    report = dict(state=8,prime=5,certificate_hash=digest(cert_path),previous_certificate=previous,
                  preceding_interval=old['coefficient_interval'],new_interval=cert['coefficient_interval'],
                  strict_containment=a<lo<=hi<b,old_width=str(b-a),new_width=str(hi-lo),improvement=str((b-a)/(hi-lo)),
                  previous_table_hash=digest(oldtable),fourier_seal_hash=SEAL_PIN,frozen_result=seal['primary'],
                  fourier_vector_hash=seal['files']['direct.json'],fourier_index_zero_based=4,frozen_fourier=coef[4],
                  fourier=point_comparison(value,outer),fourier_against_unrounded=point_comparison(value,exact),
                  fourier_minus_trial_expectation_center=str(value-center),historical_32_mode=legacy,
                  historical_fourier=point_comparison(F(legacy),outer),historical_against_previous=point_comparison(F(legacy),(a,b)),
                  general_reduction_and_real_grids=diagnostics,holdout_points_hash=digest(OUT/'holdout_points.npz'),
                  source_hash=digest(__file__))
    save(report_path,report)
    if not report['strict_containment']:
        raise ArithmeticError('Unexpected failure of strict nesting. Inspect comparison before updating the table.')
    table['coefficient_intervals'][row][index] = cert['coefficient_interval']
    table['state_eight_coefficient_certificates'][index] = dict(prime=5,path=str(cert_path),sha256=digest(cert_path))
    traces, _ = trace_inputs()
    checks = weighted_checks(traces,table)
    assert len(checks) == 9 and all(F(r['intersection'][0]) <= F(r['intersection'][1]) for r in checks)
    tail = budget(traces,table['eigenvalue_intervals'],16)[1]
    assert 0 < tail < exp_negative(F('459.26')/16)[0]
    trace_path, sig_path = OUT/'weighted_traces.json', OUT/'state_eight_signature.json'
    save(trace_path,checks)
    save(sig_path,signature(table,coef,seal['primary'],seal['files']['direct.json']))
    keys = ['count','count_through','prime_order','whole_domain','eigenvalue_intervals','coefficient_intervals',
            'eighth_fourier_holdout','state_eight_coefficient_certificates']
    current = {k:table[k] for k in keys}
    current.update(previous_table=str(oldtable),previous_table_hash=digest(oldtable),changed_coefficient=[8,5],
                   sources={str(p):digest(p) for p in [COMPARE,cert_path,report_path,trace_path,seal_path,sig_path]})
    old_rows = read(oldtable)['coefficient_intervals']
    assert [(i+1,table['prime_order'][j]) for i in range(8) for j in range(3)
            if old_rows[i][j] != current['coefficient_intervals'][i][j]] == [(8,5)]
    save(OUT/'eight_state_summary.json',current)
    print('Width improvement',float((b-a)/(hi-lo)),'48-mode inside',report['fourier']['inside'],
          '32-mode inside',report['historical_fourier']['inside'])


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    compare()
