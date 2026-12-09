"""Portable replay of the consecutive seven-state twist derivative bounds.

Supply the sealed forecast.json. Only Python and python-flint 0.9.0 are needed.
The historical state-eight verifier remains a separate standalone fixture.
"""
import argparse
from fractions import Fraction
import hashlib
import json
from math import isqrt
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent/".cert-deps"))
from flint import acb, arb, ctx, fmpq


def mellin_kernel(r):
    """Return signed Mellin weights with finite quadrature error and both tails."""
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
    # Analytic quadrature on radius-1/2 discs; the integrand has modulus < 24.
    quad=2*(end-1)*24*(arb(1)/4)**(2*order)/(1-arb(1)/4)
    signed = {n: (1 if n%3==1 else -1)*(weights[n]+arb(0,quad.upper()))
              for n in range(1,last+1) if n%3}
    # For u>=1, u^(-1/2) log(u) |a_n K| <= sqrt(3) n exp(-2 pi n u/3)/2,
    # by log(u)/u <= 1. Integrating cancels the n; sum exactly in n.
    alpha=2*arb.pi()/3
    def tail(start,first):
        q=(-alpha*start).exp()
        return arb(3).sqrt()/(2*alpha)*q**first/(1-q)
    gamma=(3/arb.pi()).sqrt()*abs(acb(arb(1)/4,r/2).gamma())**2
    return signed, tail(end,1), tail(1,last+1), gamma


def evaluate(kernel, a2=None):
    signed, height_tail, coefficient_tail, gamma = kernel
    powers={1:arb(1)}
    if a2 is not None:
        powers[2]=a2
        for n in (4,8,16):
            powers[n]=a2*powers[n//2]-powers[n//4]
    total=arb(0)
    for n,weight in signed.items():
        if n in powers:
            coeff=powers[n]
        else:
            sigma=sum(d+n//d if d*d!=n else d for d in range(1,isqrt(n)+1) if n%d==0)
            coeff=arb(0,(sigma/arb(n).sqrt()).upper())
        total+=coeff*weight
    return 8*(total+arb(0,(height_tail+coefficient_tail).upper()))/gamma


def rational_box(pair):
    lo,hi = map(Fraction,pair)
    if lo > hi:
        raise ValueError("Reversed input interval")
    return arb(fmpq(lo.numerator,lo.denominator)).union(arb(fmpq(hi.numerator,hi.denominator)))


def replay(path):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != "2c99e58a927edf7e1b4256e2b63d31b52c164b9991aa65a672d217806f0eb36d":
        raise ValueError("Expected the archived seven-state forecast")
    ctx.prec = 256
    rows = json.loads(content)["rows"]
    for row in rows:
        kernel = mellin_kernel(rational_box(row["r"]))
        for case,a2 in (("no_prime",None),("one_prime",rational_box(row["a2"]))):
            slope = evaluate(kernel,a2)
            lo,hi = map(Fraction,row[case])
            actual_lo,actual_hi = (Fraction(str(x.fmpq())) for x in (slope.lower(),slope.upper()))
            if not lo <= actual_lo <= actual_hi <= hi:
                raise ArithmeticError((row["state"],case,"outside saved enclosure"))
        print("Verified state",row["state"],row["no_prime"],row["one_prime"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forecast",type=Path)
    replay(parser.parse_args().forecast)
