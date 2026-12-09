"""Rebuild a geometry-only trial or certify and compare the saved rational polynomials."""
import argparse
from fractions import Fraction as F
from pathlib import Path

from certify_quasimode import Moments, arb, ctx, fraction_of_exact_arb, outward_decimal, polynomial
from certify_odd_prime import digest, save
from check_odd_prime import read
from eighth_trace_witness import CANDIDATE as ORIGINAL, PRED, predict
from polynomial_quasimode import solve

OUT = Path('results_eighth_richer')
RITZ = OUT/'candidate_eight_Y7_22x60.json'
PROTOCOL = Path('eighth_richer_protocol.txt')
METHODS = [('recurrence', 1024), ('hypergeometric', 1280)]


def endpoints(ball):
    assert ball.is_finite()
    return [fraction_of_exact_arb(ball.lower()), fraction_of_exact_arb(ball.upper())]


def measure(data, method, bits):
    ctx.prec = bits
    # Reconstruct only from rational strings. polynomial() checks the three walls,
    # and both the value and normal derivative at the cap exactly.
    u, residual, mu, height = polynomial(data, 7)
    products = [u*u, u*residual, residual*residual]
    degrees = list(zip(*(p.degrees() for p in products)))
    moments = Moments(height, *(max(map(int, d)) for d in degrees), method)
    norm, cross, energy = [moments.integrate(p) for p in products]
    shift = F(str(mu))
    assert norm > 0 and energy > 0
    bias = cross/norm
    rho = arb(mu) + bias
    variance = energy/norm - bias*bias
    assert variance > 0
    quantities = dict(norm=norm, cross=cross, energy=energy, rho=rho, variance=variance,
                      residual=(energy/norm).sqrt())
    return {k: list(map(str, endpoints(v))) for k, v in quantities.items()}, shift


def certify(path, prediction):
    data = read(path)
    assert len(data['states']) == 8 and F(data['Y']) == 7 and F(data['y_basis_bottom']) == F(3,4)
    checks = {}
    for method, bits in METHODS:
        balls, mu = measure(data, method, bits)
        checks[method] = dict(bits=bits, intervals=balls)
    hull = {}
    for k in balls:
        intervals = [list(map(F, r['intervals'][k])) for r in checks.values()]
        assert max(v[0] for v in intervals) <= min(v[1] for v in intervals)
        hull[k] = [min(v[0] for v in intervals), max(v[1] for v in intervals)]
    lower7 = F(prediction['seventh'][1])  # Upper endpoint of the lower neighbouring level.
    upper9 = F(prediction['ninth_strict_lower'])
    lo, hi = hull['rho']
    gap = min(lo-lower7, upper9-hi)
    assert gap > 0
    # Take independent worst endpoints in Fraction arithmetic before square roots.
    ctx.prec = METHODS[-1][1]
    raw_squared = hull['energy'][1] / hull['norm'][0]
    from certify_quasimode import qtext
    raw = endpoints(arb(qtext(raw_squared)).sqrt())[1]
    variance = hull['variance'][1]
    leakage = variance / gap**2
    outside_norm = endpoints(arb(qtext(leakage)).sqrt())[1]
    assert 0 < leakage < 1 and raw**2 >= raw_squared and outside_norm**2 >= leakage
    assert leakage*gap**2 >= variance
    a,b = map(F, prediction['strict_eighth_interval'])
    assert lower7 < a < mu-raw <= mu+raw < b < upper9
    error = variance / (gap*(1-leakage))
    interval = [outward_decimal(lo-error,18), outward_decimal(hi+error,18,True)]
    assert mu-raw < F(interval[0]) < F(interval[1]) < mu+raw
    return dict(candidate=str(path), sha256=digest(path), basis=[data['nx'],data['ny']],
                index=7, mu=str(mu), checks=checks, hull={k:list(map(str,v)) for k,v in hull.items()},
                residual_upper=str(raw), residual_upper_decimal=outward_decimal(raw,18,True),
                gap_lower=str(gap), variance_upper=str(variance), squared_leakage_upper=str(leakage),
                outside_norm_upper=str(outside_norm), raw_eigenvalue_interval=[outward_decimal(mu-raw,18),
                outward_decimal(mu+raw,18,True)], eigenvalue_interval=interval)


def compare(candidate, target, protocol):
    prediction = read(PRED)
    assert prediction == predict()
    old = certify(ORIGINAL, prediction)
    new = certify(candidate, prediction)
    archived = read(Path('results_eighth/witness.json'))
    assert archived['candidate_sha256']==old['sha256'] and archived['counted_from']==digest(PRED)
    for row in [old,new]:
        a,b=map(F,row['eigenvalue_interval']); c,d=map(F,archived['lambda_interval'])
        assert max(a,c)<=min(b,d)
    ratios = {k:str(F(old[k])/F(new[k])) for k in ('residual_upper','variance_upper','squared_leakage_upper','outside_norm_upper')}
    eligible = all(F(ratios[k])>1 for k in ('residual_upper','squared_leakage_upper'))
    save(target, dict(state=8, protocol=str(protocol), protocol_hash=digest(protocol), forecast_hash=digest(PRED),
                      previous_witness_hash=digest(Path('results_eighth/witness.json')), sources={p:digest(p) for p in
                      ['polynomial_quasimode.py','certify_quasimode.py','eighth_trace_witness.py','eighth_richer_trial.py']},
                      frozen=old, richer=new, old_over_new=ratios, prime2_pilot_eligible=eligible))
    for k in ratios:
        print(k, float(F(old[k])), float(F(new[k])), 'old/new', float(F(ratios[k])))
    print('Eighth eigenvalue',new['eigenvalue_interval'],'pilot eligible',eligible)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['construct','certify'])
    parser.add_argument('--output',type=Path,help='new construction path, default is the frozen candidate path')
    args=parser.parse_args()
    if args.action=='construct':
        path=args.output or RITZ
        if path.exists(): raise FileExistsError(path)
        save(path,solve(22,60,7.,8,'svd',1e-11))
    else:
        compare(RITZ,OUT/'ritz_comparison.json',PROTOCOL)
