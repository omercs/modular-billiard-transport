"""Unseal the frozen Fourier prediction after the richer state-eight a_3 certificate exists."""
from fractions import Fraction as F
from pathlib import Path
from unittest.mock import patch

import check_eighth_p3 as prior_grid
from certify_odd_prime import digest, save
from check_odd_prime import rational, read
from eighth_richer_p3 import COMPARE, CONFIG, FIT, OUT, PIN, RICHER
from spectral_audit.heat_and_hecke import budget, exp_negative, trace_inputs, weighted_checks

SEAL_PIN='e5171f5b8cd7bba150d0b9942b34f5e5f18ed49a8c649638d7df0f18e61c5039'
FOURIER=Path('results_eighth_fourier_precision')


def point_comparison(value,interval):
    lo,hi=interval
    return dict(inside=lo<=value<=hi,distance_to_interval=str(max(F(0),lo-value,value-hi)),
                above_lower=str(value-lo),below_upper=str(hi-value),offset_from_center=str(value-(lo+hi)/2),
                absolute_error_upper=str(max(abs(value-lo),abs(value-hi))))


def compare():
    cert_path=OUT/'certificate.json'; cert=read(cert_path)
    assert cert['verifier_hash']==digest('check_eighth_richer_p3.py')
    assert cert['trial_hash']==PIN==digest(FIT) and cert['witness_hash']==digest(COMPARE)
    assert cert['area_and_moments_hash']==digest(OUT/'area_and_moments.json') and cert['config_hash']==digest(CONFIG)
    assert len(cert['patch_hashes'])==38 and all(digest(OUT/p)==h for p,h in cert['patch_hashes'].items())
    oldtable_path=RICHER/'eight_state_summary.json';table=read(oldtable_path)
    index=table['prime_order'].index(3); row=7
    previous=next(s for s in table['state_eight_coefficient_certificates'] if s['prime']==3)
    old=read(previous['path']); assert digest(previous['path'])==previous['sha256']
    assert (old['state'],old['prime'])==(8,3) and old['coefficient_interval']==table['coefficient_intervals'][row][index]
    assert table['eigenvalue_intervals'][row]==read(COMPARE)['richer']['eigenvalue_interval']
    outer=list(map(F,cert['coefficient_interval']));exact=list(map(F,cert['coefficient_exact']));a,b=map(F,old['coefficient_interval'])
    lo,hi=outer;w=hi-lo; ql,qh=map(F,cert['expectation_hull']); center=(ql+qh)/2
    seal_path=FOURIER/'seal.json'; assert digest(seal_path)==SEAL_PIN
    seal=read(seal_path); assert all(digest(FOURIER/k)==v for k,v in seal['files'].items())
    assert seal['primary']=='direct_160_48'
    primary,=[r for r in read(FOURIER/'direct.json') if r['id']==seal['primary']]
    coef=primary['estimate']['coefficients']; assert primary['n']==len(coef)==48 and primary['bits']==160 and F(coef[0])==1
    value=F(coef[3-1]); legacy=table['eighth_fourier_holdout']['coefficients'][index]
    patches=read(CONFIG)['geometry']['patches']
    rows=[read(OUT/'x'/(p['name']+'.json')) for p in patches]
    with patch.multiple(prior_grid,CANDIDATE=FIT,OUT=OUT):
        diagnostics=prior_grid.independent_checks(patches,[(rational(r['lower']),rational(r['upper'])) for r in rows],float(center))
    saved_coverage=read('results_eighth_p3/coverage.json');geometry=read(CONFIG)['geometry']
    assert all(saved_coverage[k]==v for k,v in geometry.items())
    assert read('results_eighth_p3/boundary_segments.json')==read(CONFIG)['seams']
    report_path=OUT/'comparison.json'
    report=dict(state=8,prime=3,certificate_hash=digest(cert_path),previous_certificate=previous,
                preceding_interval=old['coefficient_interval'],new_interval=cert['coefficient_interval'],
                strict_containment=a<lo<=hi<b,old_width=str(b-a),new_width=str(w),improvement=str((b-a)/w),
                previous_table_hash=digest(oldtable_path),fourier_seal_hash=SEAL_PIN,frozen_result=seal['primary'],
                fourier_vector_hash=seal['files']['direct.json'],fourier_index_zero_based=2,frozen_fourier=coef[2],
                fourier=point_comparison(value,outer),fourier_against_unrounded=point_comparison(value,exact),
                fourier_minus_trial_expectation_center=str(value-center),historical_32_mode=legacy,
                historical_fourier=point_comparison(F(legacy),outer),
                general_reduction_and_real_grids=diagnostics,holdout_points_hash=digest(OUT/'holdout_points.npz'),
                source_hash=digest(__file__))
    save(report_path,report)
    if not (a<lo<=hi<b):raise ArithmeticError('New interval is not strictly nested; see comparison before propagating it.')
    table['coefficient_intervals'][row][index]=cert['coefficient_interval']
    table['state_eight_coefficient_certificates'][index]=dict(prime=3,path=str(cert_path),sha256=digest(cert_path))
    traces,_=trace_inputs();checks=weighted_checks(traces,table); assert len(checks)==9
    tail=budget(traces,table['eigenvalue_intervals'],16)[1]; assert 0<tail<exp_negative(F('459.26')/16)[0]
    trace_path=OUT/'weighted_traces.json'; save(trace_path,checks)
    keys=['count','count_through','prime_order','whole_domain','eigenvalue_intervals','coefficient_intervals',
          'eighth_fourier_holdout','state_eight_coefficient_certificates']
    current={k:table[k] for k in keys}
    current.update(previous_table=str(oldtable_path),previous_table_hash=digest(oldtable_path),changed_coefficient=[8,3],
                   sources={str(p):digest(p) for p in [COMPARE,cert_path,report_path,trace_path,seal_path]})
    save(OUT/'eight_state_summary.json',current)
    print('Previous interval',old['coefficient_interval'],'width ratio',float((b-a)/w))
    print('Sealed Fourier',coef[2],'inside',report['fourier']['inside'],'legacy inside',report['historical_fourier']['inside'])


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    compare()
