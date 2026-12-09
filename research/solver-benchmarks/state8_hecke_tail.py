"""Use certified coprime Hecke products to bound omitted modes before each contraction."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
from time import perf_counter

from flint import arb, arb_mat, ctx
from state8_fixed_walls import BITS, NODES, ROWS, FixedWallEquations, endpoints
from state8_fourier_interval import LOW, HIGH, bounds, exact, horner, real, theoretical_bound
from state8_split_tail import install_split_tail, run as frozen_run

PAIRS = {21:(3,7),22:(2,11)}
FACTORS = (2,3,7,11)


def factor_boxes(coefficients):
    return {str(k):endpoints(coefficients[k-1]) for k in FACTORS}


def adaptive_run():
    ctx.prec,ctx.threads = BITS,1
    start=perf_counter()
    eq=FixedWallEquations(20)
    static=install_split_tail(eq,"wall_sine")
    template=[list(map(Fraction,row)) for row in static]
    priors={n:exact(theoretical_bound(n)) for n in PAIRS}
    signed={n:(-u,u) for n,u in priors.items()}
    setup=perf_counter()-start
    t=eq.initial
    assert eq.level(t).contains(real(LOW)) and eq.level(t).contains(real(HIGH))
    a=[arb(1)]+[arb(0,v) for v in eq.priors[1:]]
    history=[]
    for step in range(1,9):
        before=factor_boxes(a)
        raw={}
        ratios={}
        for n,(i,j) in PAIRS.items():
            corners=[x*y for x in bounds(a[i-1]) for y in bounds(a[j-1])]
            raw[n]=(min(corners),max(corners))
            lo=max(raw[n][0],signed[n][0])
            hi=min(raw[n][1],signed[n][1])
            if lo>hi:
                raise ArithmeticError("Product incompatible with the previous signed enclosure")
            signed[n]=(lo,hi)
            ratios[n]=max(abs(lo),abs(hi))/priors[n]
            assert 0<=ratios[n]<=1
        components=[]
        for row,(c21,c22,rest) in enumerate(template):
            # The cached dyadics enclose prior times kernel majorant.
            # Exact rational rescaling and outward rounding preserve the bound.
            terms=[real(c21*ratios[21]).upper(),real(c22*ratios[22]).upper(),real(rest)]
            total=sum(terms).upper()
            assert 0<total and total<=eq.tail[row]
            eq.tail[row]=total
            components.append([str(exact(v)) for v in terms])
        eq.error=arb_mat([[arb(0,v+w)] for v,w in zip(eq.tail,eq.interp)])
        for i in range(ROWS):
            full=eq.tail[i]+eq.interp[i]
            assert eq.error[i,0].contains(full) and eq.error[i,0].contains(-full)
        witness=dict(input_factors=before,unclipped={n:list(map(str,v)) for n,v in raw.items()},
                     signed={n:list(map(str,v)) for n,v in signed.items()},
                     caps={n:str(max(map(abs,v))) for n,v in signed.items()},
                     component_uppers=components,tail_upper=[str(exact(v)) for v in eq.tail])
        t,a,diag=eq.contract(t,a,"gram")
        level,coef=bounds(eq.level(t)),bounds(a[4])
        history.append(dict(iteration=step,seconds=perf_counter()-start,lambda_exact=list(map(str,level)),
                       a5_exact=list(map(str,coef)),lambda_width=str(level[1]-level[0]),
                       a5_width=str(coef[1]-coef[0]),output_factors=factor_boxes(a),tail_witness=witness,**diag))
    wall=horner(eq.matrices,t)*arb_mat([[v] for v in a])+eq.error
    assert all(v.contains(0) for v in wall.entries())
    return dict(case="A",tail_policy="adaptive_products",modes=20,method="gram",nodes=NODES,bits=BITS,
                bessel_bits=BITS+128,wall_count=ROWS,wall_x=list(map(str,eq.x)),
                coarse_lambda=list(map(str,(LOW,HIGH))),t_initial=endpoints(eq.initial),
                r_origin=str(exact(eq.origin)),final_r=endpoints(eq.origin+eq.scale*t),
                final_coefficients=[endpoints(v) for v in a],physical_residuals=[endpoints(v) for v in wall.entries()],
                tail_upper=history[-1]["tail_witness"]["tail_upper"],
                interpolation_upper=[str(exact(v)) for v in eq.interp],
                static_component_uppers=static,component_uppers=components,prior_caps={n:str(v) for n,v in priors.items()},
                history=history,monotonic_start=start,setup_seconds=setup)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("treatment",choices=("F","A","S"))
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    result=adaptive_run() if args.treatment=="A" else frozen_run({"F":"C","S":"D"}[args.treatment])
    result["treatment"]=args.treatment
    args.output.write_text(json.dumps(result,indent=2)+"\n")
