"""Post-holdout sensitivity of the twisted central slope to individual prime inputs."""
import argparse
from fractions import Fraction as F

import initial_packet_weights as base
from flint import acb, arb, ctx
from height_current import symmetric
from height_current_spectrum import write_or_check
from phase_published_modes import real
from state8_reflection_prime import degree_bound, geometry
from state8_twist3 import FORECAST, OUT, END, box, chi, coefficients, integrated_tail, mellin_weights


def evaluate():
    ctx.prec=352
    r,primes=geometry()
    cut,panels,order=30,5,36
    weights=mellin_weights(r,cut,panels,order)
    q=real(F(1,panels))
    quad=2*(END-1)*200000*q**(2*order)/(1-q)*sum(degree_bound(n) for n in range(1,cut+1) if chi(n))
    remainder=symmetric((quad+integrated_tail(END,1)+integrated_tail(1,cut+1)).upper())
    gamma=(3/arb.pi()).sqrt()*abs(acb(real(F(1,4)),r/2).gamma())**2
    results={}
    for indexes in ((),(2,),(5,),(2,5)):
        a=coefficients({p:primes[p] for p in indexes},cut)
        val=sum(chi(n)*c*w[0] for n,(c,w) in enumerate(zip(a,weights),1))
        results[str(list(indexes))]=box(8*(val+remainder)/gamma)
    return dict(forecast_sha256=base.digest(FORECAST),bits=ctx.prec,cut=cut,panels_per_unit=panels,order=order,
                slope_with_each_input_set=results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=evaluate()
    write_or_check(OUT/"twist3_sensitivity.json",result,args.check)
    print(result["slope_with_each_input_set"])
