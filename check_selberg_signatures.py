"""Post-construction Fourier holdout and pooled spectral checks."""
from math import sqrt
from fractions import Fraction as F
import numpy as np
from scipy.optimize import minimize_scalar
from certify_quasimode import ctx,arb,qtext
from certify_odd_prime import save,digest
from check_selberg_geometry import ROOT,read,hull
from maass_experiment import Collocation,Basis,pullback,matvec,relative
from selberg_geometric_trace import encode


def ball(pair):
    lo,hi=map(lambda s:arb(qtext(s)),pair)
    return lo.union(hi)


def fourier():
    spectral_range=list(map(float,read(ROOT/'seventh_prediction.json')['seventh_strict_interval']))
    left,right=[sqrt(x-.25) for x in spectral_range]
    config=dict(n=30,q=48,heights=(.235,.29),order=192,offset=.37)
    fit=Collocation(**config)
    r=(left+right)/2
    for width in ((right-left)/2,1e-5):
        opt=minimize_scalar(lambda delta:fit.fit(r+delta)['score'],bounds=(-width,width),
                            method='bounded',options={'xatol':1e-14})
        assert opt.success
        r+=opt.x
    f=fit.fit(r)
    c=f['coefficients']
    rng=np.random.default_rng(381740)
    z=rng.uniform(.015,.485,70)+1j*rng.uniform(.27,.75,70)
    def wave(z):
        return matvec(Basis(z,len(c),224)(r),c)
    error=relative(wave(z),wave(pullback(z)))
    return dict(r=r,lambda_estimate=.25+r*r,coefficient_estimates=[float(c[p-1]) for p in (2,3,5)],
                relative_holdout_error=error,seed=381740,points=70,config=config,training_score=f['score'])


def main():
    ctx.prec=384
    hold=fourier()
    certs={j:read(ROOT/f'state_{j}.json') for j in range(2,8)}
    seven=certs[7]
    assert float(seven['lambda_interval'][0])<hold['lambda_estimate']<float(seven['lambda_interval'][1])
    assert all(float(a)<v<float(b) for (a,b),v in zip(seven['signature'],hold['coefficient_estimates']))
    assert hold['relative_holdout_error']<1e-8
    historical=read('results_galerkin/extended_validation.json')['states']
    old_checks=[]
    for j in range(2,7):
        prime_values={v['prime']:v['coefficient'] for v in historical[j-1]['primes']}
        for p,(a,b) in zip((2,3,5),certs[j]['signature']):
            assert F(a)<F(prime_values[p])<F(b)
            old_checks.append(dict(state=j,prime=p,estimate=prime_values[p]))
    levels=[read('results_second_state/recurrence.json')['first_interval']]+[certs[j]['lambda_interval'] for j in range(2,8)]
    sig=[[v['interval'] for v in read('results_odd_prime/first_state_signature.json')]]+[certs[j]['signature'] for j in range(2,8)]
    pooled=[]
    for d in (4,16,20):
        weights=[(-ball(iv)/d).exp() for iv in levels]
        _,h=hull(d,1)
        remaining=arb(qtext(str(h)))-sum((-arb(qtext(iv[1]))/d).exp() for iv in levels)
        assert remaining>0
        for k,p in enumerate((2,3,5)):
            center=sum(w*ball(row[k]) for w,row in zip(weights,sig))
            radius=remaining*(p+1)/arb(p).sqrt()
            lo,hi=hull(d,p)
            # Different interval widths across m and tau; consistency requires intersection.
            lower=(center-radius).lower()
            upper=(center+radius).upper()
            assert lower<arb(qtext(str(hi))) and arb(qtext(str(lo)))<upper,(d,p,center,radius,float(lo),float(hi))
            pooled.append(dict(denominator=d,prime=p,remaining_unweighted_upper=encode(remaining),
                               enclosure=encode((center-radius).union(center+radius))))
    save(ROOT/'signature_holdout.json',dict(seventh_fourier=hold,previous_estimates=old_checks,
            trace_checks=pooled,eigenvalue_intervals=levels,coefficient_intervals=sig,
            prime_order=[2,3,5],state_order=list(range(1,8)),census_sha256=digest(ROOT/'count_and_validation.json')))
    print(hold)


if __name__=='__main__':
    main()
