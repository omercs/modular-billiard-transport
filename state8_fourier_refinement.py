"""Fixed-iteration refinement of the previously isolated eighth odd state."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
from time import perf_counter

from flint import arb, arb_mat, ctx
from state8_fourier_interval import (
    A5_TARGET, HIGH, LAMBDA_TARGET, LOW, ArcEquations, bounds, exact, real
)


def tighten(equations, nodes):
    modes = equations.modes
    h = equations.scale
    assert nodes % 2 == 0 and equations.initial.abs_upper() < 1
    # Half the nodes on [-1,1] have distance at most h in the r parameter.
    product = h**(nodes//2) * (2*h)**(nodes//2)
    k = modes+1
    for j in range(modes):
        x = real(Fraction(2*j+1,4*modes))
        u = 2*arb.pi()*(1-x*x).sqrt()
        q = (-u).exp()
        assert u > 5 and 0 < q and q < 1
        s = 1/(1-q)
        tail = (arb.pi()/(2*k*u)).sqrt() * q**k * (
            k*k*s + 2*k*q*s*s + q*(1+q)*s**3)
        gaussian = (arb.pi()/(2*u)).sqrt() * (1/(2*u)).exp()
        interpolation = gaussian * product * sum(
            prior*q**n for n,prior in enumerate(equations.priors,1))
        assert 0 < tail and tail < equations.tail[j]
        assert 0 < interpolation and interpolation < equations.interp[j]
        equations.tail[j] = tail.upper()
        equations.interp[j] = interpolation.upper()
    equations.total_err = arb_mat([[arb(0,tail+interp)] for tail,interp
                                   in zip(equations.tail,equations.interp)])
    for j in range(modes):
        radius = equations.tail[j]+equations.interp[j]
        assert equations.total_err[j,0].contains(radius) and equations.total_err[j,0].contains(-radius)


def run(modes, nodes, bits, budget):
    ctx.prec = bits
    ctx.threads = 1
    start = perf_counter()
    equations = ArcEquations(modes,nodes,bits)
    if budget == "tight":
        tighten(equations,nodes)
    setup = perf_counter()-start
    t = equations.initial
    coefficients = [arb(1)] + [arb(0,prior) for prior in equations.priors[1:]]
    assert equations.level(t).contains(real(LOW)) and equations.level(t).contains(real(HIGH))
    history = []
    first_joint = None
    for iteration in range(1,9):
        contracted = equations.contract(t,coefficients)
        if contracted is None:
            raise ArithmeticError("Contraction excluded the only box")
        t,coefficients = contracted
        level, a5 = bounds(equations.level(t)), bounds(coefficients[4])
        elapsed = perf_counter()-start
        w, v = level[1]-level[0], a5[1]-a5[0]
        assert w > 0 and v > 0
        if first_joint is None and w <= LAMBDA_TARGET and v <= A5_TARGET:
            first_joint = iteration
        history.append(dict(iteration=iteration, lambda_exact=list(map(str,level)),
                            a5_exact=list(map(str,a5)), lambda_width=str(w), a5_width=str(v),
                            seconds=elapsed, halfwidth_allowances_approx=equations.last_allowances))
    if first_joint is None:
        raise ArithmeticError("Original joint target missed")
    return dict(modes=modes,nodes=nodes,bits=bits,bessel_bits=bits+128,budget=budget,
                coarse_lambda=list(map(str,(LOW,HIGH))), starting_t=list(map(str,bounds(equations.initial))),
                r_origin=str(exact(equations.origin)), setup_seconds=setup, monotonic_start=start,
                first_joint_iteration=first_joint, history=history,
                tail_upper=[str(exact(t)) for t in equations.tail],
                interpolation_upper=[str(exact(v)) for v in equations.interp])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modes",type=int)
    parser.add_argument("nodes",type=int)
    parser.add_argument("bits",type=int)
    parser.add_argument("budget",choices=("original","tight"))
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.modes,args.nodes,args.bits,args.budget),indent=2)+"\n")
