"""Eighth odd eigenvalue, from frozen two-time trace prediction to PDE witness."""
import argparse
from fractions import Fraction as F
from pathlib import Path

from certify_quasimode import ctx,arb,qtext,verify
from certify_isolation import rounded_interval,dyadic
from certify_odd_prime import save,digest
from check_selberg_geometry import ROOT,read,runs,hull
from predict_seventh import decimal
from polynomial_quasimode import solve
from certify_second_state import rayleigh

OUT=Path('results_eighth')
PRED=OUT/'prediction.json'
CANDIDATE=OUT/'candidate_eight_Y7_18x48.json'


def predict():
    ctx.prec=384
    source=ROOT/'signature_holdout.json'
    levels=read(source)['eigenvalue_intervals']
    assert len(levels)==7 and all(F(v[1])<F(w[0]) for v,w in zip(levels,levels[1:]))
    tails={}
    budgets=[]
    for d in (16,20):
        l,h=hull(d,1)
        lo=arb(qtext(str(l)))-sum((-arb(qtext(s[0]))/d).exp() for s in levels)
        hi=arb(qtext(str(h)))-sum((-arb(qtext(s[1]))/d).exp() for s in levels)
        assert lo>0 and hi>=lo
        tails[d]=(lo.lower(),hi.upper())
        budgets.append(dict(time=f'1/{d}',lower=dyadic(lo.lower()),upper=dyadic(hi.upper()),
                            source_directories=[f"window_1_{d}/b{t['bits']}_t{t['trace_cutoff_exclusive']}_u{t['integration_end']}" for t in runs(d,1)]))
    low=-16*tails[16][1].log()
    ratio=tails[16][0]/tails[20][1]
    high=-80*ratio.log()
    rest=tails[16][1]-(-high/16).exp()
    assert rest>0
    ninth=-16*rest.log()
    l,h,n=decimal(low),decimal(high,True),decimal(ninth)
    assert tails[16][1]<(-arb(qtext(l))/16).exp()
    assert ratio>(-arb(qtext(h))/80).exp()
    assert rest<(-arb(qtext(n))/16).exp()
    assert F(levels[-1][1])<F(l)<F(h)<F(n)
    return dict(strict_eighth_interval=[l,h],ninth_strict_lower=n,heat_budgets=budgets,
                original_seven=digest(source),seventh=levels[-1])


def witness(rebuild):
    prediction=read(PRED)
    assert prediction==predict()
    if rebuild:
        # The only inputs to construction are geometry, basis and requested count.
        data=solve(18,48,7.,8,'svd',1e-11)
        save(CANDIDATE,data)
    a,b=map(F,prediction['strict_eighth_interval'])
    checks=[]
    for method,bits in [('recurrence',768),('hypergeometric',1024)]:
        record=verify(CANDIDATE,bits,method,index=7,output=OUT/f'residual_{method}.json')
        l,h=map(F,record['lambda_interval'])
        assert a<l<h<b
        rho,var=rayleigh(CANDIDATE,7,method)
        gap=min((rho-arb(qtext(prediction['seventh'][1]))).lower(),
                (arb(qtext(prediction['ninth_strict_lower']))-rho).lower())
        t=var/gap**2
        assert gap>0 and 0<t<1
        error=var/(gap*(1-t))
        interval=rounded_interval(rho-error,rho+error,15)
        assert l<F(interval[0])<F(interval[1])<h
        checks.append(dict(method=method,interval=interval,gap_lower=dyadic(gap),projection_squared_upper=dyadic(t.upper()),
                           variance=var.str(40),rho=rho.str(40)))
    assert checks[0]['interval']==checks[1]['interval']
    result=dict(state=8,lambda_interval=checks[0]['interval'],checks=checks,
                counted_from=digest(PRED),candidate_sha256=digest(CANDIDATE))
    save(OUT/'witness.json',result)
    print(result['lambda_interval'])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['predict','construct','verify'])
    action=ap.parse_args().action
    OUT.mkdir(exist_ok=True)
    if action=='predict':
        data=predict()
        save(PRED,data)
        print(data['strict_eighth_interval'],data['ninth_strict_lower'])
    else:
        witness(action=='construct')
