"""Central derivative and independent right-half-plane check of the odd completed L-function."""
import argparse
from fractions import Fraction as F
from math import factorial

import initial_packet_weights as base
from flint import acb, arb, ctx
from height_current import symmetric
from height_current_spectrum import out, write_or_check
from phase_published_modes import nodes, real
from state8_reflection_prime import degree_bound, geometry, kernel, smooth_coeff


def tail(start, n0):
    # Integral of y^4 exp(-k y) from start, then a geometric majorant over n.
    k=2*arb.pi()*n0
    a=real(start)
    poly=sum(factorial(4)//factorial(4-j)*a**(4-j)/k**(j+1) for j in range(5))
    ratio=real(F(n0+1,n0)**2)*(-2*arb.pi()*a).exp()
    return n0**2*poly*(-k*a).exp()/(2*(1-ratio))


def experiment(bits,order,panels_per_unit,cut):
    ctx.prec=bits
    r,primes=geometry()
    end=12
    step=F(1,panels_per_unit)
    scale=real(step)  # disc radius 1/2, so half-length / radius = step.
    # Each per-n raw integrand is bounded by 30,000 on every disc.
    quadrature=2*(end-1)*30000*scale**(2*order)/(1-scale)
    deriv, value=arb(0),arb(0)
    for i in range((end-1)*panels_per_unit):
        left=1+i*step
        for y,w in nodes(left,left+step,order):
            dq = w*y.sqrt()*y.log()
            vq = w*(y**4-1/y**3)
            total=arb(0)
            for n in range(1,cut+1):
                coef=smooth_coeff(n,primes)
                if coef is None:
                    coef=symmetric(degree_bound(n).upper())
                total+=n*coef*kernel(2*arb.pi()*n*y,r)
            deriv+=dq*total
            value+=vq*total
    raw_error=sum(degree_bound(n) for n in range(1,cut+1))*quadrature+tail(end,1)+tail(1,cut+1)
    derivative=8*(deriv+symmetric(raw_error.upper()))
    lambda4=4*(value+symmetric(raw_error.upper()))

    # Independent absolutely convergent Dirichlet computation at s=4.
    N=160
    lo=arb(0)
    for n in range(1,N+1):
        coef=smooth_coeff(n,primes)
        if coef is None:
            coef=symmetric(degree_bound(n).upper())
        lo+=coef/n**4
    lo+=symmetric((real(F(2,3))/real(N)**real(F(3,2))).upper())
    gamma=abs(acb(arb(5)/2,r/2).gamma())**2/arb.pi()**5
    direct=lo*gamma
    assert direct.contains(lambda4) and not lambda4.contains(0)
    assert not derivative.contains(0)
    central_factor=abs(acb(real(F(3,4)),r/2).gamma())**2/arb.pi()**real(F(3,2))
    record=dict(bits=bits,order=order,panels_per_unit=panels_per_unit,last_retained_index=cut,
                input_primes=[2,3,5],ordinary_central_derivative=out(derivative/central_factor),
                central_derivative=out(derivative),value4_split_mellin=out(lambda4),
                value4_direct_dirichlet=out(direct),dirichlet_L4=out(lo),
                value_negative3_continuation=out(-lambda4))
    # Retain additional decimal places for the small normalized completed values.
    for key,val in (("central_derivative",derivative),("value4_split_mellin",lambda4),
                    ("value4_direct_dirichlet",direct),("value_negative3_continuation",-lambda4)):
        a,b=base.bounds(val)
        record[key]=[base.outward_decimal(a,34),base.outward_decimal(b,34,upper=True)]
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    grids=[experiment(256,33,4,6),experiment(320,30,6,10)]
    joint={}
    for key in ("central_derivative","ordinary_central_derivative","value4_split_mellin",
                "value4_direct_dirichlet","value_negative3_continuation"):
        lo=max(F(row[key][0]) for row in grids)
        hi=min(F(row[key][1]) for row in grids)
        assert lo <= hi
        joint[key]=[base.outward_decimal(lo,34),base.outward_decimal(hi,34,upper=True)]
    data=dict(normalization="pi^(-(s+1)) Gamma((s+1+ir)/2) Gamma((s+1-ir)/2) L(s)",
              inputs=base.digest(base.COUNT),grids=grids,intersection=joint)
    write_or_check(base.ROOT/"results_eighth_height8"/"mellin_test.json",data,args.check)
    print(joint)


if __name__=="__main__":
    main()
