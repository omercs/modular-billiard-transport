"""Portable interval certificate for a simple central zero, with just r and a_2.

Requires python-flint 0.9.0. Uses no reference rows or other project modules.
See state8_twist3_log.txt for the modular and Mellin identities.
"""
from math import isqrt
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent/".cert-deps"))
from flint import acb, arb, ctx


def check():
    ctx.prec=256
    r=arb("20.10669468").union(arb("20.10669469"))
    a2=arb("0.85").union(arb("0.86"))
    order, last, end=32,24,32
    gauss=[arb.legendre_p_root(order,j,weight=True) for j in range(order)]
    weights=[arb(0) for _ in range(last+1)]
    midpoint=r.mid()
    theta=arb.pi()/3
    for panel in range((end-1)*4):
        center=1+arb(2*panel+1)/8
        for z,w in gauss:
            u=center+z/8
            factor=w/8*u.log()/u.sqrt()
            for n in range(1,last+1):
                if n%3==0:
                    continue
                x=2*arb.pi()*n*u/3
                v=x/2
                dshift=(-r.lower()*theta-v).exp()*(1/v+theta*(arb.pi()/(2*v)).sqrt())
                dreal=(-x).exp()/x
                k=acb(x).bessel_k(acb(0,midpoint)).real
                k+=arb(0,(abs(r-midpoint)*min(dshift.upper(),dreal.upper())).upper())
                weights[n]+=factor*k
    powers={1:arb(1),2:a2}
    for n in (4,8,16):
        powers[n]=a2*powers[n//2]-powers[n//4]
    # Analytic quadrature on radius-1/2 discs; the integrand has modulus < 24.
    quad=2*(end-1)*24*(arb(1)/4)**(2*order)/(1-arb(1)/4)
    total=arb(0)
    for n in range(1,last+1):
        if n%3==0:
            continue
        sigma=sum(d+n//d if d*d!=n else d for d in range(1,isqrt(n)+1) if n%d==0)
        coeff=powers[n] if n in powers else arb(0,(sigma/arb(n).sqrt()).upper())
        sign=1 if n%3==1 else -1
        total+=sign*coeff*(weights[n]+arb(0,quad.upper()))
    # For u>=1, u^(-1/2) log(u) |a_n K| <= sqrt(3) n exp(-2 pi n u/3)/2,
    # by log(u)/u <= 1. Integrating cancels the n; sum exactly in n.
    alpha=2*arb.pi()/3
    def tail(start,first):
        q=(-alpha*start).exp()
        return arb(3).sqrt()/(2*alpha)*q**first/(1-q)
    error=tail(end,1)+tail(1,last+1)
    gamma=(3/arb.pi()).sqrt()*abs(acb(arb(1)/4,r/2).gamma())**2
    slope=8*(total+arb(0,error.upper()))/gamma
    if not slope>0:
        raise ArithmeticError("Central derivative sign unresolved")
    def decimal_bound(endpoint,upper=False):
        v=endpoint.fmpq()*10**8
        units=int(v.ceil()) if upper else int(v.floor())
        whole,fraction=divmod(abs(units),10**8)
        return f"{'-' if units<0 else ''}{whole}.{fraction:08d}"
    return decimal_bound(slope.lower()),decimal_bound(slope.upper(),True)


if __name__=="__main__":
    lo,hi=check()
    print(f"Ordinary central derivative in [{lo}, {hi}]")
