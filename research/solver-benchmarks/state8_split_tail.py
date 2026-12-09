"""State-eight fixed-wall certificates with two individually bounded omitted modes."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from flint import arb, arb_mat, ctx
from state8_fixed_walls import BITS, NODES, ROWS, FixedWallEquations, endpoints
from state8_fourier_interval import HIGH, LOW, bounds, exact, horner, real, theoretical_bound

CASES = {"A": (20,"original"), "B": (20,"individual"), "C": (20,"wall_sine"), "D": (22,"original")}


def install_split_tail(eq, policy):
    assert eq.modes == 20 and policy in ("individual","wall_sine")
    priors = {n:theoretical_bound(n) for n in (21,22)}
    components = []
    for i,position in enumerate(eq.x):
        x = real(position)
        u = 2*arb.pi()*(1-x*x).sqrt()
        q = (-u).exp()
        assert u > 5 and 0 < q and q < 1
        terms = []
        for n in (21,22):
            sine = min(arb(1), (2*n*x).sin_pi().abs_upper()) if policy=="wall_sine" else arb(1)
            terms.append((priors[n]*sine*q**n*(arb.pi()/(2*n*u)).sqrt()).upper())
        k = 23
        s = 1/(1-q)
        remainder = ((arb.pi()/(2*k*u)).sqrt()*q**k*(k*k*s+2*k*q*s*s+q*(1+q)*s**3)).upper()
        terms.append(remainder)
        total = sum(terms).upper()
        assert 0 < total and total < eq.tail[i]
        eq.tail[i] = total
        components.append([str(exact(v)) for v in terms])
    eq.error = arb_mat([[arb(0,v+w)] for v,w in zip(eq.tail,eq.interp)])
    for j in range(ROWS):
        full = eq.tail[j]+eq.interp[j]
        assert eq.error[j,0].contains(full) and eq.error[j,0].contains(-full)
    return components


def run(case):
    modes,policy = CASES[case]
    ctx.prec,ctx.threads = BITS,1
    start = perf_counter()
    eq = FixedWallEquations(modes)
    components = [] if policy=="original" else install_split_tail(eq,policy)
    setup = perf_counter()-start
    t = eq.initial
    assert eq.level(t).contains(real(LOW)) and eq.level(t).contains(real(HIGH))
    a = [arb(1)]+[arb(0,v) for v in eq.priors[1:]]
    history = []
    for step in range(1,9):
        t,a,diag = eq.contract(t,a,"gram")
        level,coef = bounds(eq.level(t)),bounds(a[4])
        history.append(dict(iteration=step,seconds=perf_counter()-start,
                            lambda_exact=list(map(str,level)),a5_exact=list(map(str,coef)),
                            lambda_width=str(level[1]-level[0]),a5_width=str(coef[1]-coef[0]),**diag))
    wall = horner(eq.matrices,t)*arb_mat([[v] for v in a])+eq.error
    assert all(v.contains(0) for v in wall.entries())
    return dict(case=case,modes=modes,tail_policy=policy,method="gram",nodes=NODES,bits=BITS,
                bessel_bits=BITS+128,wall_count=ROWS,wall_x=list(map(str,eq.x)),
                coarse_lambda=list(map(str,(LOW,HIGH))),t_initial=endpoints(eq.initial),
                r_origin=str(exact(eq.origin)),final_r=endpoints(eq.origin+eq.scale*t),
                final_coefficients=[endpoints(v) for v in a],physical_residuals=[endpoints(v) for v in wall.entries()],
                tail_upper=[str(exact(v)) for v in eq.tail],interpolation_upper=[str(exact(v)) for v in eq.interp],
                component_order=["mode_21","mode_22","from_23"],component_uppers=components,
                history=history,monotonic_start=start,setup_seconds=setup)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case",choices=CASES)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.write_text(json.dumps(run(args.case),indent=2)+"\n")
