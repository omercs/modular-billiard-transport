"""Check both row budgets and the implemented interpolants for the state-eight grids."""
import argparse
import hashlib
import json
from fractions import Fraction
from math import isqrt
from pathlib import Path
from zipfile import ZipFile

from flint import acb, arb, arb_poly, ctx, fmpq
from state8_fourier_interval import ArcEquations


def ball(q):
    q = Fraction(q)
    return arb(fmpq(q.numerator, q.denominator))


def dyadic(v):
    m, e = v.man_exp()
    return Fraction(int(m)) * Fraction(2)**int(e)


def divisor_sum(n):
    return sum(d + (n//d if d*d != n else 0)
               for d in range(1, isqrt(n)+1) if n % d == 0)


def independent_kernel(u, r):
    # exp(-u cosh(v)) cos(r v) is entire in v. All parameters are real on the path.
    stop = arb(6)
    value = acb.integral(lambda v, _: (-u*v.cosh()).exp()*(r*v).cos(),
                         0, stop, abs_tol=arb(2)**-560, rel_tol=arb(2)**-520)
    assert value.is_finite() and value.imag.contains(0)
    # A tangent lower bound for cosh controls the entire real semi-infinite tail.
    remainder = (-u*stop.cosh()).exp() / (u*stop.sinh())
    return value.real + arb(0, remainder.upper())


def omitted_majorant(q, u1, modes):
    a = modes+1
    s = 1/(1-q)
    series = q**a * (a*a*s + 2*a*q*s**2 + q*(1+q)*s**3)
    return series*(arb.pi()/(2*a*u1)).sqrt()


def higher_precision_entry(modes, nodes, bits, origin, j, n, t):
    # Rebuild exactly one signed matrix entry with the same origin, nodes,
    # interpolator and special-function guard policy, changing precision only.
    with ctx.workprec(bits):
        x = ball(Fraction(2*j+1,4*modes))
        u = (2*arb.pi()*(1-x*x).sqrt())*n
        sine = (2*n*x).sin_pi()
        sample = [ball(Fraction(2*i,nodes-1)-1) for i in range(nodes)]
        values = []
        for ti in sample:
            order = acb(0,origin+ti/16)
            with ctx.workprec(bits+128):
                k = acb(u).bessel_k(order)
            assert k.is_finite() and k.imag.contains(0)
            values.append(sine*k.real)
        polynomial = arb_poly.interpolate(sample,values,algorithm="newton")
        coefficients = [polynomial[i] for i in range(nodes)]
    # Use the same 640-bit Horner evaluation and the identical input t.
    value = arb(0)
    for c in reversed(coefficients):
        value = value*t+c
    return value


def audit_grid(modes, nodes, bits):
    ctx.prec = bits
    solver = ArcEquations(modes,nodes,bits)
    ctx.prec = 640
    h = arb(1)/16
    assert solver.scale == h and nodes % 2 == 0
    left = (ball("404.01") - arb(1)/4).sqrt()
    right = (ball("407.54") - arb(1)/4).sqrt()
    assert solver.initial.contains((left-solver.origin)/h) and solver.initial.contains((right-solver.origin)/h)
    assert solver.initial.abs_upper() < 1
    priors = [arb(divisor_sum(n))/arb(n).sqrt() for n in range(1,modes+1)]
    for n, bound in enumerate(solver.priors,1):
        assert dyadic(bound)**2 * n >= divisor_sum(n)**2
    rows, probes, precision_probes = [], [], []
    for j in range(modes):
        x = ball(Fraction(2*j+1,4*modes))
        y = ((1-x)*(1+x)).sqrt()
        u1 = 2*arb.pi()*y
        q = (-u1).exp()
        assert u1 > 5 and 4*q < 1
        a = modes+1
        trunc = omitted_majorant(q, u1, modes)
        summands = [prior*q**n for n,prior in enumerate(priors,1)]
        original_interp = 2*(2*h)**nodes * sum(summands)
        original_tail = a*a*q**a/(1-4*q)
        assert original_interp.upper() <= solver.interp[j] and original_tail.upper() <= solver.tail[j]
        # Half the equispaced nodes have the same sign as t, so their distances
        # in r are at most h. For all n>=1 the Gaussian factor decreases with u.
        factor = (arb.pi()/(2*u1)).sqrt()*(1/(2*u1)).exp()
        assert factor < 2
        interp = factor * h**(nodes//2)*(2*h)**(nodes//2) * sum(summands)
        assert 0 < trunc and trunc < solver.tail[j]
        assert 0 < interp and interp < solver.interp[j]
        rows.append(dict(row=j+1, x=str(Fraction(2*j+1,4*modes)),
                         used_tail_upper=str(dyadic(solver.tail[j])),
                         audited_tail_upper=str(dyadic(trunc.upper())),
                         used_interpolation_upper=str(dyadic(solver.interp[j])),
                         audited_interpolation_upper=str(dyadic(interp.upper()))))
    # Endpoints, center and points strictly between interpolation nodes. Test
    # low, prime-five and high modes both near the corner and away from it.
    cases = [(0,1,"-1"),(0,5,"-11/17"),(modes//2,5,"0"),
             (modes//2,modes,"7/19"),(modes-1,1,"11/17"),(modes-1,modes,"1")]
    for j, n, param in cases:
        x = ball(Fraction(2*j+1,4*modes))
        t = ball(param)
        r = solver.origin + h*t
        u = 2*arb.pi()*n*((1-x)*(1+x)).sqrt()
        expected = (2*arb.pi()*n*x).sin() * independent_kernel(u,r)
        coefficients = [matrix[j,n-1] for matrix in solver.coefficients]
        value = arb(0)
        for c in reversed(coefficients):
            value = value*t + c
        allowance = 2*(-u).exp()*(2*h)**nodes
        observed = abs(expected-value)
        enclosed = value + arb(0, allowance.upper())
        assert enclosed.contains(expected)
        shift = 4*(allowance + value.rad() + expected.rad())
        assert not (enclosed + shift).overlaps(expected)
        probes.append(dict(row=j+1, mode=n, t=param,
                           difference_upper=str(dyadic(observed.upper())),
                           allowance_lower=str(dyadic(allowance.lower())),
                           difference_below_analytic_allowance=bool(observed < allowance),
                           interpolant_radius=str(dyadic(value.rad())),
                           control_shift_upper=str(dyadic(shift.upper())),
                           shifted_value_rejected=True))
        if n == modes:
            refined = higher_precision_entry(modes,nodes,bits+256,solver.origin,j,n,t)
            assert refined.rad() < value.rad()
            assert (refined+arb(0,allowance.upper())).contains(expected)
            precision_probes.append(dict(row=j+1,mode=n,t=param,original_bits=bits,
                          increased_bits=bits+256,original_radius=str(dyadic(value.rad())),
                          increased_radius=str(dyadic(refined.rad())),
                          allowance_lower=str(dyadic(allowance.lower())),
                          difference_below_analytic_allowance=bool(abs(refined-expected)<allowance)))
    return dict(modes=modes,nodes=nodes,bits=bits,audit_bits=640,rows=rows,probes=probes,
                precision_probes=precision_probes)


def reference_wall_checks():
    # Open the independent public record only after the blind grid audits.
    archive = Path(__file__).resolve().parent / "state_eight_replay.zip"
    with ZipFile(archive) as z:
        data = z.read("state_eight_replay/reference_comparison/lmfdb_1.0.1.11.1.txt")
    assert hashlib.sha256(data).hexdigest() == "bb3a22c35d3d0077b0392aa9b2159b1c3c53baf46c82e57766178fe3f5873ef2"
    form = json.loads(b"\n".join(line for line in data.splitlines() if not line.startswith(b"#")))
    assert (form["maass_label"],form["symmetry"],Fraction(form["coefficients"][0])) == ("1.0.1.11.1",1,1)
    ctx.prec = 640
    r,dr = map(ball,(form["spectral_parameter"],form["spectral_error"]))
    modes = 20
    results = []
    for where in ["1/9","19/41"]:
        x = ball(where)
        u1 = 2*arb.pi()*((1-x)*(1+x)).sqrt()
        q = (-u1).exp()
        wall = arb(0)
        for n in range(1,modes+1):
            u = n*u1
            # For real r, |dK/dr| <= exp(-u) int_0^infty v exp(-u v^2/2)dv.
            k = independent_kernel(u,r) + arb(0,(dr*(-u).exp()/u).upper())
            field = (2*arb.pi()*n*x).sin()*k
            an = ball(form["coefficients"][n-1]) + arb(0,ball(form["coefficient_errors"][n-1]).upper())
            wall += an*field
            if n == 5:
                displacement = ball("0.000001")*field
        tail = omitted_majorant(q,u1,modes)
        wall += arb(0,tail.upper())
        shifted = wall+displacement
        assert wall.contains(0) and not shifted.contains(0)
        results.append(dict(x=where,modes=modes,
                       residual=list(map(str,(dyadic(wall.lower()),dyadic(wall.upper())))),
                       shifted_residual=list(map(str,(dyadic(shifted.lower()),dyadic(shifted.upper())))),
                       tail_upper=str(dyadic(tail.upper()))))
    return results


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    out=p.parse_args().output
    if out.exists():
        raise FileExistsError(out)
    grids=[audit_grid(*config) for config in [(20,48,384),(22,52,416)]]
    result=dict(grids=grids,public_wall_holdouts=reference_wall_checks())
    out.write_text(json.dumps(result,indent=2)+"\n")
    print("Checked 42 rows, 12 integral probes, 2 public wall holdouts and all shifted controls.")
