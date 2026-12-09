"""Enclose both norm distributions of the preselected BKL shape packet.

Run from anywhere with the project's python-flint installation available.
The output and --check contain no floating-point estimates.
"""
import argparse
from fractions import Fraction as F
import hashlib
from math import isqrt
import json
from pathlib import Path

from certify_quasimode import (
    Moments, arb, ctx, flint, fmpq, fmpq_mpoly_ctx, fraction_of_exact_arb,
    outward_decimal, polynomial, qpair, qtext,
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_initial_packet" / "weights.json"
COUNT = "results_eighth_height8/prime5/eight_state_summary.json"
FROZEN = "spectral_audit/frozen_trials.json"
BITS = 180


def digest(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def load(path):
    return json.loads((ROOT / path).read_text())


def to_fraction(q):
    return F(int(q.p), int(q.q))


def sqrt_bounds(q):
    if q < 0:
        raise ValueError("Negative radicand")
    scale = 1 << BITS
    n = isqrt((q.numerator * scale**2) // q.denominator)
    return F(n, scale), F(n + 1, scale)


def bounds(ball):
    if not ball.is_finite():
        raise ArithmeticError("Nonfinite integral")
    return fraction_of_exact_arb(ball.lower()), fraction_of_exact_arb(ball.upper())


def display(interval):
    lo, hi = interval
    assert lo <= hi
    return [outward_decimal(lo, 20), outward_decimal(hi, 20, upper=True)]


def add_intervals(intervals):
    return tuple(map(sum, zip(*intervals)))


def complement(interval):
    lo, hi = interval
    return max(F(0), 1-hi), min(F(1), 1-lo)


def rectangle(poly, inverse_y=False):
    """Exact integral as c+d log(2), integrating physical monomials."""
    constant = fmpq(0)
    logarithm = fmpq(0)
    for (i, j), coefficient in poly.terms():
        i, j = int(i), int(j)
        weighted_x = coefficient * fmpq(1, (i+1) * 2**(i+1))
        power = j if inverse_y else j+1
        if power == 0:
            logarithm += weighted_x
        else:
            constant += weighted_x * fmpq(2**power-1, power)
    return constant, logarithm


def shifted_legendre(z, count):
    one = flint.fmpq_poly([1])
    basis = [one, z]
    for j in range(2, count):
        basis.append(((2*j-1)*z*basis[-1] - (j-1)*basis[-2])/j)
    return basis[:count]


def separated_overlap(candidate, index):
    """Reassemble from the Legendre vector in s=2x, t=y-1 on [0,1]^2."""
    t = flint.fmpq_poly([0, 1])
    x, y = t/2, t+1  # univariate symbols for separate integrals
    cap = qtext(candidate["Y"])
    anchor = qtext(candidate["y_basis_bottom"])
    horizontal = (x*(fmpq(1, 2)-x))**2 / 2  # includes dx=ds/2
    vertical = t**2*(1-t)**2*(cap-y)**2

    def unit_integral(poly):
        return sum(c/(k+1) for k, c in enumerate(poly))

    def divided_integral(poly):
        # J_k=int_0^1 t^k/(1+t) dt; J_0=log(2), J_k=1/k-J_(k-1).
        a, b = fmpq(0), fmpq(1)
        total_a, total_b = fmpq(0), fmpq(0)
        for k, c in enumerate(poly):
            if k:
                a, b = fmpq(1, k)-a, -b
            total_a += c*a
            total_b += c*b
        return total_a, total_b

    xs = [(unit_integral(horizontal*p), unit_integral(horizontal*p*x**2))
          for p in shifted_legendre(4*x-1, candidate["nx"])]
    ys = [(divided_integral(vertical*p), divided_integral(vertical*p*(y**2-1)))
          for p in shifted_legendre((2*y-cap-anchor)/(cap-anchor), candidate["ny"])]
    coeffs = candidate["states"][index]["coefficient_rationals"]
    result = [fmpq(0), fmpq(0)]
    for i, (x0, x2) in enumerate(xs):
        for j, (y0, y2) in enumerate(ys):
            c = qpair(coeffs[i*len(ys)+j])
            for k in range(2):
                result[k] += c*(x2*y0[k] + x0*y2[k])
    return tuple(result)


def trial_norms(trial, residual, cap, bits, method):
    ctx.prec = bits
    uu, rr = trial**2, residual**2
    ix, iy = (max(int(p.degrees()[k]) for p in (uu, rr)) for k in (0, 1))
    integral = Moments(cap, ix, iy, method)
    norm, error = integral.integrate(uu), integral.integrate(rr)
    assert norm > 0 and error >= 0
    return norm, error


def modal_weight(row, intervals, cutoff, packet, packet_norm):
    i = row["state"]-1
    candidate = load(row["candidate"])
    assert digest(row["candidate"]) == row["candidate_sha256"]
    assert row["zero_based_state_index"] == i
    assert row["coefficient_rationals"] == candidate["states"][i]["coefficient_rationals"]
    trial, residual, mu, cap = polynomial(candidate, i)
    assert cap >= 2
    mu_q = to_fraction(mu)
    left, right = intervals[i]
    # The archived refined interval is for the exact eigenvalue.
    # The trial shift itself can fall just outside that narrow interval.
    upper_neighbor = intervals[i+1][0] if i+1 < len(intervals) else cutoff
    gaps = [upper_neighbor-mu_q]
    if i:
        gaps.append(mu_q-intervals[i-1][1])
    gap = min(gaps)
    assert gap > 0 and max(abs(mu_q-left), abs(mu_q-right)) < gap

    coeff = rectangle(packet*trial, inverse_y=True)
    assert coeff == separated_overlap(candidate, i)
    n1, e1 = trial_norms(trial, residual, cap, 1024, "recurrence")
    n2, e2 = trial_norms(trial, residual, cap, 1280, "hypergeometric")
    assert n1.overlaps(n2) and e1.overlaps(e2)
    norm, error = n1.intersection(n2), e1.intersection(e2)
    eta2 = bounds(error)[1] / (bounds(norm)[0]*gap**2)
    assert 0 <= eta2 < 1
    # Sign-align the eigenfunction with the real trial; rationalize 1-cos.
    cos_lower = sqrt_bounds(1-eta2)[0]
    distance = sqrt_bounds(2*eta2/(1+cos_lower))[1]
    raw = arb(coeff[0]) + arb(coeff[1])*arb(2).log()
    approx_lo, approx_hi = bounds(abs(raw)/(norm*arb(packet_norm)).sqrt())
    w = (max(F(0), approx_lo-distance)**2, min(F(1), approx_hi+distance)**2)
    spec = (left-F(1, 4), right-F(1, 4))
    r = sqrt_bounds(spec[0])[0], sqrt_bounds(spec[1])[1]
    record = dict(mode=i+1, trial=row["candidate"], trial_sha256=row["candidate_sha256"],
                  eigenvalue=display((left, right)), shift=str(mu_q), gap_lower=str(gap),
                  overlap_raw_constant_and_log2=list(map(str, coeff)),
                  normalized_trial_overlap_abs=display((approx_lo, approx_hi)),
                  trial_eigenfunction_distance_upper=display((0, distance))[1],
                  spatial_weight=display(w))
    return w, r, spec, record


def calculate():
    saved = load(COUNT)
    cutoff = F(saved["count_through"])
    assert saved["count"] == 8 and cutoff == F("459.26")
    intervals = [tuple(map(F, pair)) for pair in saved["eigenvalue_intervals"]]
    assert len(intervals) == 8 and intervals[0][0] > F(1, 4)
    assert all(a < b for a, b in intervals)
    assert all(intervals[i][1] < intervals[i+1][0] for i in range(7))
    assert intervals[-1][1] < cutoff
    x, y = fmpq_mpoly_ctx.get(("x", "y"), "lex").gens()
    profile = x*(fmpq(1, 2)-x)*(y-1)**2*(2-y)**2
    raw = y*profile
    for height in (1, 2):
        assert raw.subs({"y":height}) == raw.derivative(1).subs({"y":height}) == 0
    for wall in (0, fmpq(1,2)):
        assert raw.subs({"x":wall}) == 0
    n, logpart = rectangle(profile**2)
    assert n == fmpq(1,604800) and logpart == 0
    assert rectangle(x*profile**2)[0] == n/4
    assert rectangle(y*profile**2)[0] == 3*n/2
    dirichlet_energy = rectangle(raw.derivative(0)**2 + raw.derivative(1)**2)[0] / n
    shifted = -y**2*(raw.derivative(0).derivative(0)+raw.derivative(1).derivative(1))-raw/4
    assert shifted % y == 0
    fourth = to_fraction(rectangle((shifted//y)**2)[0]/n)
    second = to_fraction(dirichlet_energy)-F(1,4)
    assert to_fraction(rectangle(profile*(shifted//y))[0]/n) == second

    trials = load(FROZEN)["states"]
    assert [row["state"] for row in trials] == list(range(1, 9))
    modes = [modal_weight(row, intervals, cutoff, profile, n) for row in trials]
    return dict(
        definition="initial_packet_protocol.txt",
        inputs_sha256={p:digest(p) for p in ("initial_packet_protocol.txt", FROZEN, COUNT, "certify_quasimode.py")},
        python_flint=flint.__version__, norm_squared_raw=str(n),
        mean_laplacian_exact=str(dirichlet_energy), mean_frequency_squared_exact=str(second),
        mean_frequency_fourth_exact=str(fourth), ninth_eigenvalue_strict_lower=str(cutoff),
        verification="Two exact overlap constructions agree coefficient by coefficient in Q + Q log(2). Trial and residual norms intersect for both moment methods.",
        **norm_budget(modes, cutoff, second, fourth))


def norm_budget(modes, cutoff, second, fourth):
    """Enclose both norms from an ordered initial block of modal weights."""
    weight = [m[0] for m in modes]
    captured = add_intervals(weight)
    tail = complement(captured)
    assert 0 < tail[0] <= tail[1] < 1
    moment1, moment2, moment4 = [], [], []
    for w, r, spec, record in modes:
        moment1.append(tuple(w[k]*r[k] for k in (0,1)))
        moment2.append(tuple(w[k]*spec[k] for k in (0,1)))
        moment4.append(tuple(w[k]*spec[k]**2 for k in (0,1)))
    sum1, sum2, sum4 = map(add_intervals, (moment1, moment2, moment4))
    tail2 = second-sum2[1], second-sum2[0]
    tail4 = fourth-sum4[1], fourth-sum4[0]
    r9_squared = cutoff-F(1,4)
    assert tail2[1] >= r9_squared*tail[0] and tail4[1] >= r9_squared*tail2[0]
    assert tail4[1] > 0 and tail2[0] > 0
    # Lower bounds by the frequency floor and interpolation of moments
    # (Hölder); upper bound by Cauchy-Schwarz on omitted modes only.
    tlo = max(tail[0]*sqrt_bounds(r9_squared)[0], sqrt_bounds(tail2[0]**3/tail4[1])[0])
    thi = sqrt_bounds(tail[1]*tail2[1])[1]
    # Weight the tail by (r²-b²), b=sqrt(cutoff-1/4). Jensen applied
    # to 1/(b+sqrt(x)) bounds the mean of 1/(b+r) from below.
    b_lo, b_hi = sqrt_bounds(r9_squared)
    excess_lo = tail2[0]-r9_squared*tail[1]
    assert excess_lo > 0
    rms_hi = sqrt_bounds((tail4[1]-r9_squared*tail2[0])/excess_lo)[1]
    jensen_lo = b_lo*tail[0]+excess_lo/(b_hi+rms_hi)
    tlo = max(tlo, jensen_lo)
    assert 0 < tlo <= thi
    conserved_tail = tlo/(tlo+sum1[1]), thi/(thi+sum1[0])
    records = []
    for i, (_, _, _, record) in enumerate(modes):
        a, b = moment1[i]
        other = add_intervals(moment1[:i] + moment1[i+1:])
        record["conserved_weight"] = display((a/(a+other[1]+thi), b/(b+other[0]+tlo)))
        records.append(record)
    return dict(
        modes=records, first_eight_spatial=display(captured), remaining_spatial=display(tail),
        remaining_frequency_second_moment=display(tail2),
        remaining_frequency_fourth_moment=display(tail4),
        remaining_frequency_first_moment=display((tlo, thi)),
        support_weighted_jensen_lower=outward_decimal(jensen_lo, 20),
        remaining_conserved=display(conserved_tail), first_eight_conserved=display(complement(conserved_tail)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare with the saved result")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with checks enabled")
    result = calculate()
    if args.check:
        assert result == json.loads(args.output.read_text())
        print("Reproduced all eight rows and both remaining-weight bounds.")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2)+"\n")
    for row in result["modes"]:
        print(row["mode"], row["spatial_weight"], row["conserved_weight"])
    print("remaining", result["remaining_spatial"], result["remaining_conserved"])
