"""Replay the richer state-eight witness and enclose its normalized prime-5 coefficient."""
import argparse
from fractions import Fraction as F
from math import isqrt

from certify_odd_prime import digest, save
from certify_quasimode import outward_decimal
from check_eighth_p5 import area_check
from check_eighth_richer_p3 import intersection, interval_sum
from check_odd_prime import rational, read
from eighth_richer_p5 import CASES, COMPARE, CONFIG, FIT, OUT, PIN, configuration, patchfile
from eighth_richer_trial import PRED, certify as spectral_certificate, predict


from refine_eighth_richer_p5 import NAME as REFINED_NAME, verify as verify_refinement


def setup_checks():
    config = read(CONFIG)
    assert config == configuration()
    witness, forecast = read(COMPARE), read(PRED)
    assert digest(PRED) == witness['forecast_hash'] and forecast == predict()
    fit = spectral_certificate(FIT, forecast)
    assert fit == witness['richer']
    areas = area_check(config['geometry'])
    assert len(areas['patches']) == 43 and len(areas['totals']) == 6
    setup = dict(config_hash=digest(CONFIG), witness_hash=digest(COMPARE), candidate_hash=PIN,
                 replayed_moments={k:v['bits'] for k,v in fit['checks'].items()},
                 norm=fit['hull']['norm'], squared_leakage_upper=fit['squared_leakage_upper'],
                 area_verifier_hash=digest('check_eighth_p5.py'), areas=areas)
    save(OUT/'area_and_moments.json', setup)
    return config, setup


def normalized(raw, norm, root):
    denominators = [n*s for n in norm for s in root]
    assert min(denominators) > 0
    corners = [v/d for v in raw for d in denominators]
    lo, hi = min(corners), max(corners)
    # Signed squaring is monotone, including for the negative prime-5 expectation.
    for n in norm:
        l, h = lo*n, hi*n
        assert 5*l*abs(l) <= raw[0]*abs(raw[0]) and raw[1]*abs(raw[1]) <= 5*h*abs(h)
    return lo, hi


def certify():
    config, setup = setup_checks()
    tag = digest(CONFIG)
    scale = 10**70
    floor = isqrt(5*scale**2)
    root = [F(floor,scale), F(floor+1,scale)]
    assert root[0]**2 < 5 < root[1]**2
    norm = list(map(F,setup['norm']))
    patches = config['geometry']['patches']
    orders, rows, hashes, groups = {}, {}, {}, {}
    refinement = None
    for order, bits, tiles in CASES:
        data = {}
        for p in patches:
            path = patchfile(order,p)
            rec = read(path)
            hashes[str(path.relative_to(OUT))] = digest(path)
            assert (rec['config'],rec['candidate_sha256'],rec['patch'],rec['order'],rec['bits'],rec['x_tiles']) == (tag,PIN,p,order,bits,tiles)
            assert rec['calls'] > 0 and p['name'] not in data
            lo, hi = [rational(rec[k]) for k in ('lower','upper')]
            assert lo <= hi
            data[p['name']] = (lo,hi)
        assert len(data) == 43
        if order == 'x':
            coarse_total = normalized(interval_sum(data.values()),norm,root)
            parent, = [p for p in patches if p['name'] == REFINED_NAME]
            data[REFINED_NAME], refinement = verify_refinement(parent)
            refinement.update(cell=REFINED_NAME,order='x',initial_expectation=list(map(str,coarse_total)))
        raw = interval_sum(data.values())
        orders[order] = normalized(raw,norm,root)
        rows[order] = data
        groups[order] = []
        for group in config['geometry']['reciprocal_pairs']:
            down = interval_sum(data[k] for k in group['direct'])
            common = intersection(data[group['up']],down)
            groups[order].append(dict(**group,direct_sum=list(map(str,down)),overlap=list(map(str,common))))
        assert len(groups[order]) == 5
    overlaps = {k:list(map(str,intersection(rows['x'][k],rows['t'][k]))) for k in rows['x']}
    intersection(orders['x'],orders['t'])
    ql, qh = min(v[0] for v in orders.values()), max(v[1] for v in orders.values())
    t, M = F(setup['squared_leakage_upper']), 6/root[0]
    assert 5*M**2 >= 36 and 0 < t < 1 and -M < ql <= qh < M
    lo, hi = (ql-M*t)/(1-t), (qh+M*t)/(1-t)
    coeff = [outward_decimal(lo,18),outward_decimal(hi,18,True)]
    assert F(coeff[0]) <= lo <= hi <= F(coeff[1])
    cert = dict(state=8,prime=5,trial_hash=PIN,config_hash=tag,verifier_hash=digest(__file__),
                witness_hash=digest(COMPARE),area_and_moments_hash=digest(OUT/'area_and_moments.json'),
                patch_hashes=hashes,refinement=refinement,pairwise_overlaps=overlaps,reciprocal_checks=groups,
                sqrt5_interval=list(map(str,root)),
                expectation_by_order={k:list(map(str,v)) for k,v in orders.items()},
                expectation_hull=list(map(str,(ql,qh))),expectation_width=str(qh-ql),
                operator_norm_upper=str(M),squared_leakage_upper=str(t),
                width_from_projection=str(2*M*t/(1-t)),width_from_quadrature=str((qh-ql)/(1-t)),
                coefficient_exact=list(map(str,(lo,hi))),coefficient_interval=coeff,
                coefficient_width=str(F(coeff[1])-F(coeff[0])))
    save(OUT/'certificate.json',cert)
    print('Certificate',coeff,'width',float(F(cert['coefficient_width'])),flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['setup','certify'])
    if parser.parse_args().action == 'setup':
        setup_checks()
        print('Both moment methods and all six analytic areas matched.')
    else:
        certify()
