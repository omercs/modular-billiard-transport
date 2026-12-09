"""Certify one frozen trial and record the exact leakage screen for prime 5."""
from fractions import Fraction as F
from pathlib import Path

from certify_odd_prime import digest, save
from certify_quasimode import arb, ctx, qtext, outward_decimal
from check_eighth_richer import holdout
from check_odd_prime import read
from eighth_precision_trial import FIT, OUT, PROTOCOL
from eighth_richer_trial import PRED, certify, endpoints, predict

DECISION = OUT/'screen.json'
WITNESS = OUT/'spectral_witness.json'
BASE = Path('results_eighth_richer/residual_fit_comparison.json')
BASE_PIN = '0f279a95a479a86fb300558272897c58509e9786ba211921bdffd59f2248fd3f'
TARGET = F('1.02e-14')


def method_bound(values,mu,forecast):
    (nl,nh),(cl,ch),(el,eh) = [list(map(F,values[k])) for k in ('norm','cross','energy')]
    assert 0 < nl <= nh and 0 < el <= eh
    biases = [c/n for c in (cl,ch) for n in (nl,nh)]
    a,b = min(biases),max(biases)
    var = eh/nl - (0 if a<=0<=b else min(a*a,b*b))
    rho = mu+a,mu+b
    gap = min(rho[0]-F(forecast['seventh'][1]),F(forecast['ninth_strict_lower'])-rho[1])
    assert var>0 and gap>0
    t = var/gap**2
    ctx.prec = 1280
    raw = endpoints(arb(qtext(eh/nl)).sqrt())[1]
    assert raw**2 >= eh/nl and 0 < t < 1
    return dict(residual_upper=str(raw),residual_decimal_upper=outward_decimal(raw,20,True),
                centered_variance_upper=str(var),gap_lower=str(gap),rho=list(map(str,rho)),
                squared_leakage_upper=str(t),passes=t<=TARGET)


def run():
    candidate = read(FIT)
    meta = candidate['residual_fit']
    assert meta['constructor_sha256']==digest('eighth_precision_trial.py') and meta['protocol_sha256']==digest(PROTOCOL)
    assert meta['basis_source_sha256']==digest('polynomial_quasimode.py') and digest(BASE)==BASE_PIN
    old = read(BASE)['richer']
    forecast = read(PRED)
    assert forecast==predict() and digest(PRED)==read(BASE)['forecast_hash']
    row = certify(FIT,forecast)
    save(WITNESS,row)
    methods = {name:method_bound(r['intervals'],F(row['mu']),forecast) for name,r in row['checks'].items()}
    combined = method_bound(row['hull'],F(row['mu']),forecast)
    bounds = [F(r['squared_leakage_upper']) for r in [*methods.values(),combined,row]]
    t = max(bounds)
    raw = max(F(r['residual_upper']) for r in [*methods.values(),combined,row])
    grid = holdout(FIT)
    grid['orders'] = [79,167]
    grid['raw_relative_difference'] = abs(grid['raw_residual']/float(raw)-1)
    grid['variance_relative_difference'] = abs(grid['centered_variance']/float(F(combined['centered_variance_upper']))-1)
    grid['norm_absolute_difference'] = abs(grid['norm']-float(F(row['hull']['norm'][0])))
    grid['rho_absolute_difference'] = abs(grid['rho']-float(F(row['hull']['rho'][0])))
    lo,hi = map(F,row['eigenvalue_interval'])
    prev_lo,prev_hi = map(F,old['eigenvalue_interval'])
    assert max(lo,prev_lo)<=min(hi,prev_hi)
    result = dict(state=8,trial=str(FIT),candidate_sha256=digest(FIT),forecast_sha256=digest(PRED),
                  baseline_sha256=BASE_PIN,protocol_sha256=digest(PROTOCOL),witness_sha256=digest(WITNESS),
                  source_sha256={p:digest(p) for p in ['check_eighth_precision_trial.py','certify_quasimode.py',
                     'eighth_richer_trial.py','eighth_trace_witness.py','check_eighth_richer.py']},
                  methods=methods,combined=combined,raw_residual_upper=str(raw),squared_leakage_upper=str(t),
                  gate=str(TARGET),passed=t<=TARGET,threshold_to_bound=str(TARGET/t),
                  raw_improvement=str(F(old['residual_upper'])/raw),
                  leakage_improvement=str(F(old['squared_leakage_upper'])/t),
                  baseline_residual_upper=old['residual_upper'],baseline_squared_leakage_upper=old['squared_leakage_upper'],
                  eigenvalue_interval=row['eigenvalue_interval'],previous_eigenvalue_interval=old['eigenvalue_interval'],
                  fresh_grid=grid)
    save(DECISION,result)
    print('Residual',float(raw),'squared leakage',float(t),'passes',result['passed'],
          'eigenvalue',row['eigenvalue_interval'],flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions.')
    run()
