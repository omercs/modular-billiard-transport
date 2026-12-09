"""Certified first-eight occupations for a vertical phase on the archived packet."""
import argparse
import json
from fractions import Fraction as F

import initial_packet_weights as base
from certify_quasimode import arb, ctx, flint, fmpq, fmpq_mpoly_ctx, polynomial
from flint import acb

FOLDER = base.ROOT / "results_phase_packet"
FIRST = "results_initial_packet/weights.json"
K = -4


def frequency_moments(raw, y, norm, k):
    """Conjugate A-1/4 by exp(ik log y) and integrate exact polynomials."""
    lap = -y**2*(raw.derivative(0).derivative(0)+raw.derivative(1).derivative(1))
    re = lap + (k*k-fmpq(1,4))*raw
    im = k*(raw-2*y*raw.derivative(1))
    assert re % y == im % y == 0
    p = raw//y
    second = base.rectangle(p*(re//y))[0]/norm
    fourth = base.rectangle((re//y)**2+(im//y)**2)[0]/norm
    assert base.rectangle(p*(im//y))[0] == 0
    return base.to_fraction(second), base.to_fraction(fourth)


def integrated_x(poly):
    coeffs = [fmpq(0)]*(int(poly.degrees()[1])+1)
    for (i, j), c in poly.terms():
        coeffs[int(j)] += c*fmpq(1,(int(i)+1)*2**(int(i)+1))
    return flint.fmpq_poly(coeffs)


def phase_integral(poly, k, shifted):
    """Integrate p(y) y^(ik-1) on [1,2]. Global phase cancels in weights."""
    z = acb(0,k)
    power = (z*arb(2).log()).exp()
    zero_moment = (power-1)/z if k else acb(arb(2).log())
    total = acb(0)
    if shifted:
        jmoment = zero_moment
        for j, c in enumerate(poly(flint.fmpq_poly([1,1]))):
            if j:
                jmoment = (power-j*jmoment)/(j+z)
            total += c*jmoment
    else:
        for j,c in enumerate(poly):
            m = (2**j*power-1)/(j+z) if j else zero_moment
            total += c*m
    return total


def template(w, level, record):
    lo, hi = (F(v)-F(1,4) for v in level)
    r = base.sqrt_bounds(lo)[0], base.sqrt_bounds(hi)[1]
    return w, r, (lo,hi), record


def compare(new, original):
    delta = F(new[0])-F(original[1]), F(new[1])-F(original[0])
    return base.display(delta)


def calculate():
    first = base.load(FIRST)
    frozen = base.load(base.FROZEN)["states"]
    count = base.load(base.COUNT)
    x,y = fmpq_mpoly_ctx.get(("x", "y"), "lex").gens()
    env = x*(fmpq(1,2)-x)*(y-1)**2*(2-y)**2
    n = fmpq(1,604800)
    second,fourth = frequency_moments(y*env,y,n,K)
    s0,f0 = frequency_moments(y*env,y,n,0)
    assert (s0,f0)==(F(first["mean_frequency_squared_exact"]),F(first["mean_frequency_fourth_exact"]))
    assert second-s0 == K**2
    modes = []
    for i,(source,old,level) in enumerate(zip(frozen,first["modes"],count["eigenvalue_intervals"])):
        assert source["state"] == old["mode"] == i+1
        assert base.digest(source["candidate"]) == old["trial_sha256"] == source["candidate_sha256"]
        u,res,mu,cap = polynomial(base.load(source["candidate"]),i)
        n1,e1 = base.trial_norms(u,res,cap,1024,"recurrence")
        n2,e2 = base.trial_norms(u,res,cap,1280,"hypergeometric")
        assert n1.overlaps(n2) and e1.overlaps(e2)
        denom = (n1.intersection(n2)*arb(n)).sqrt()
        coeffs = integrated_x(env*u)
        raw = phase_integral(coeffs,K,False)
        cross = phase_integral(coeffs,K,True)
        assert raw.overlaps(cross) and raw.conjugate().overlaps(phase_integral(coeffs,-K,True))
        original = base.bounds(abs(phase_integral(coeffs,0,True))/denom)
        old_approx = tuple(map(F,old["normalized_trial_overlap_abs"]))
        assert old_approx[0] <= original[0] <= original[1] <= old_approx[1]
        approx = base.bounds(abs(raw)/denom)
        dist = F(old["trial_eigenfunction_distance_upper"])
        w = max(F(0),approx[0]-dist)**2, min(F(1),approx[1]+dist)**2
        record = dict(mode=i+1, trial_sha256=source["candidate_sha256"],
                      trial_eigenfunction_distance_upper=str(dist),
                      normalized_trial_overlap_abs=base.display(approx), spatial_weight=base.display(w))
        modes.append(template(w,level,record))
    result = base.norm_budget(modes,F(count["count_through"]),second,fourth)
    for row,old in zip(result["modes"],first["modes"]):
        for key in ("spatial_weight","conserved_weight"):
            row["change_"+key] = compare(row[key],old[key])
    for key in ("remaining_spatial","remaining_conserved"):
        result["change_"+key] = compare(result[key],first[key])
    result.update(phase_k=K,mean_frequency_squared_exact=str(second),
                  mean_frequency_fourth_exact=str(fourth),input_sha256={
                      p:base.digest(p) for p in (FIRST,base.COUNT,base.FROZEN,"phase_packet_protocol.txt")})
    return result


def finish(result, filename, check):
    path = FOLDER/filename
    if check:
        assert result == json.loads(path.read_text()), path
    else:
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = calculate()
    finish(result,"first_eight.json",args.check)
    print(result["first_eight_spatial"],result["first_eight_conserved"])
