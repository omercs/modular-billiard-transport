"""Second odd eigenvalue count by two trace constraints in the comparison strip."""
import contextlib
import io
import json
from fractions import Fraction as F
from math import factorial
from pathlib import Path

from certify_quasimode import Moments, arb, ctx, polynomial, qtext, verify
from certify_isolation import certify, dyadic, rounded_interval
from certify_odd_prime import CANDIDATE, digest, save

SECOND=Path('results_certification/candidate_svd_Y6_16x42_states6.json')


def comparison():
    # Lower bound from Machin's identity and alternating arctangent sums.
    pi=16*sum(F((-1)**k,(2*k+1)*5**(2*k+1)) for k in range(4))-F(4,239)
    def potential(n,t):
        return F(1,4)+3*pi*pi*n*n*sum((2*t)**k/factorial(k) for k in range(13))
    bounds={}
    for n,cuts in [(1,['0','.285','.600','.810']),(2,['0','.120'])]:
        cuts=list(map(F,cuts))
        for i,(l,r) in enumerate(zip(cuts,cuts[1:])):
            divisor=2 if r==cuts[-1] else 1
            bounds[f'n{n}_{l}_{r}']=potential(n,l)+(pi/(divisor*(r-l)))**2
        bounds[f'n{n}_tail']=potential(n,cuts[-1])
    return bounds


def rayleigh(candidate,index,method):
    u,R,mu,Y=polynomial(json.loads(candidate.read_text()),index)
    products=[u*u,u*R,R*R]
    powers=[e for p in products for e,_ in p.terms()]
    moments=Moments(Y,max(i for i,j in powers),max(j for i,j in powers),method)
    N,C,E=[moments.integrate(p) for p in products]
    rho=arb(mu)+C/N
    variance=E/N-(C/N)**2
    assert N>0 and variance>0
    return rho,variance


def calculate(method,bits):
    ctx.prec=bits
    with contextlib.redirect_stdout(io.StringIO()):
        first=certify(CANDIDATE,bits)
        second=verify(SECOND,bits,method,index=1)
    beta=min(comparison().values())
    assert beta>F('149.86')
    a,b=map(F,first['lambda_interval'])
    l,r=map(F,second['lambda_interval'])
    assert a<=b<l<=r<beta
    rho,v=rayleigh(SECOND,1,method)
    gap=min((rho-arb(qtext(str(b)))).lower(),(arb(qtext(str(beta)))-rho).lower())
    t=v/gap**2
    assert gap>0 and t<1
    err=v/(gap*(1-t))
    lo,hi=rho-err,rho+err
    assert lo>arb(qtext(str(l))) and hi<arb(qtext(str(r)))
    second_interval=rounded_interval(lo,hi,15)
    rho1,var1=rayleigh(CANDIDATE,0,method)
    gap1=arb(qtext(second_interval[0]))-rho1
    assert gap1>0
    first_t=(var1/gap1**2).upper()
    return dict(method=method,bits=bits,second_original=second['lambda_interval'],
                second_interval=second_interval,second_r_interval=rounded_interval(
                   (lo-arb(1)/4).sqrt(),(hi-arb(1)/4).sqrt(),15),
                second_projection_squared_upper=dyadic(t.upper()),
                first_interval=rounded_interval(rho1-var1/gap1,rho1,15),
                first_projection_squared_upper=dyadic(first_t),
                third_lower_exact=str(beta),third_lower_display='149.86',
                comparison_components={k:str(v) for k,v in comparison().items()},
                first_candidate_sha256=digest(CANDIDATE),second_candidate_sha256=digest(SECOND),
                verifier_sha256=digest(__file__))


if __name__=='__main__':
    out=Path('results_second_state')
    out.mkdir(exist_ok=True)
    data=[calculate('recurrence',768),calculate('hypergeometric',1024)]
    for key in ['first_interval','second_interval','second_r_interval']:
        assert data[0][key]==data[1][key]
    for r in data:
        save(out/(r['method']+'.json'),r)
    print(json.dumps({key:data[0][key] for key in ['first_interval','second_interval','second_r_interval','third_lower_display']},indent=2))
