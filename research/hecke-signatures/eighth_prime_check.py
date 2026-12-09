"""Three local observables, an independent Fourier holdout, and the eight-state table."""
from fractions import Fraction as F
from math import sqrt

import numpy as np
from scipy.optimize import minimize_scalar
from certify_quasimode import arb,ctx,qpair,qtext,polynomial,Moments
from certify_inversion import Evaluator,BOXES
from certify_odd_prime import save,digest
from selberg_state_signatures import grid,verify_local
from maass_experiment import Collocation,Basis,matvec,pullback,relative
from check_selberg_geometry import ROOT,read,hull
from eighth_trace_witness import OUT,PRED,CANDIDATE
from seventh_full_prime import OUT as SEVENTH


def fourier(window):
    a,b=(sqrt(float(v)-.25) for v in window)
    config=dict(n=32,q=55,heights=(.23,.30),order=192,offset=.39)
    collocation=Collocation(**config)
    r=(a+b)/2
    for width in ((b-a)/2,1e-5):
        fit=minimize_scalar(lambda u:collocation.fit(r+u)['score'],bounds=(-width,width),
                            method='bounded',options={'xatol':1e-14})
        assert fit.success
        r+=fit.x
    sol=collocation.fit(r)
    c=sol['coefficients']
    rng=np.random.default_rng(2026120108)
    z=rng.uniform(.015,.485,96)+1j*rng.uniform(.27,.77,96)
    def evaluate(points):
        return matvec(Basis(points,len(c),224)(r),c)
    error=relative(evaluate(z),evaluate(pullback(z)))
    np.savez(OUT/'fourier_holdout_points.npz',points=z)
    return dict(r=float(r),lambda_estimate=float(.25+r*r),coefficients=[float(c[p-1]) for p in (2,3,5)],
                seed=2026120108,points=96,relative_error=error,config=config)


def main():
    data=read(CANDIDATE)
    w=read(OUT/'witness.json')
    assert w['candidate_sha256']==digest(CANDIDATE) and w['counted_from']==digest(PRED)
    u,_,_,Y=polynomial(data,7)
    trial=Evaluator({**data,'states':[data['states'][7]]})
    assert Y==trial.Y==7
    square=u*u
    boxes={**BOXES,5:['41/200','6/25','121/100','61/50']}
    outputs=[]
    signature=[]
    for proof,order in zip(w['checks'],['x','y']):
        ctx.prec=1024
        norm=Moments(Y,*map(int,square.degrees()),proof['method']).integrate(square)
        angle=arb(qpair(proof['projection_squared_upper']))
        primes=[verify_local(p,box,trial,Y,square,norm,angle,order) for p,box in boxes.items()]
        outputs.append(dict(order=order,method=proof['method'],primes=primes))
    for a,b in zip(outputs[0]['primes'],outputs[1]['primes']):
        assert a['interval']==b['interval']
        p=a['prime']
        v=grid(p,boxes[p],data,7)
        assert abs(v-float(arb(a['quotient'].strip('[]'))))<2e-10
        a['independent_real_quotient']=v
        signature.append(a['interval'])
    save(OUT/'local_coefficients.json',dict(state=8,prime_order=[2,3,5],intervals=signature,runs=outputs,
                                            witness_hash=digest(OUT/'witness.json')))
    hold=fourier(read(PRED)['strict_eighth_interval'])
    assert F(w['lambda_interval'][0])<F(hold['lambda_estimate'])<F(w['lambda_interval'][1])
    assert all(F(a)<F(c)<F(b) for (a,b),c in zip(signature,hold['coefficients']))
    assert hold['relative_error']<1e-8
    base=read(ROOT/'signature_holdout.json')
    levels=base['eigenvalue_intervals']+[w['lambda_interval']]
    sig=base['coefficient_intervals']+[signature]
    sig[6][0]=read(SEVENTH/'certificate.json')['coefficient_interval']
    ctx.prec=384
    def ball(iv):
        a,b=(arb(qtext(x)) for x in iv)
        return a.union(b)
    trace_checks=[]
    for d in (4,16,20):
        weights=[(-ball(iv)/d).exp() for iv in levels]
        rest=arb(qtext(str(hull(d,1)[1])))-sum((-arb(qtext(iv[1]))/d).exp() for iv in levels)
        assert rest>0
        for k,p in enumerate((2,3,5)):
            center=sum(wi*ball(s[k]) for wi,s in zip(weights,sig))
            err=rest*(p+1)/arb(p).sqrt()
            l,h=hull(d,p)
            assert (center-err).lower()<arb(qtext(str(h))) and arb(qtext(str(l)))<(center+err).upper()
            trace_checks.append(dict(time=f'1/{d}',prime=p,all_eight_consistent=True))
    save(OUT/'eight_state_summary.json',dict(count=8,count_through=read(PRED)['ninth_strict_lower'],
                eigenvalue_intervals=levels,coefficient_intervals=sig,prime_order=[2,3,5],
                whole_domain=[[1,2],[1,3],[1,5],[7,2]],other_coefficients='local enclosures',
                eighth_fourier_holdout=hold,trace_consistency=trace_checks,
                seventh_full_hash=digest(SEVENTH/'certificate.json'),eighth_local_hash=digest(OUT/'local_coefficients.json')))
    print(signature,hold,flush=True)


if __name__=='__main__':
    main()
