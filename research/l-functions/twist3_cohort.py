"""Replay the frozen consecutive-state twist forecasts and separate contour checks."""
import argparse
import json
import platform
import time
from fractions import Fraction

import initial_packet_weights as base
from flint import acb, arb, ctx
from height_current_spectrum import interval
from phase_published_modes import real
from verify_twist3_cohort import evaluate, mellin_kernel


OUT = base.ROOT / "results_twist3_cohort"
PROTOCOL = "twist3_cohort_protocol.txt"
PROTOCOL_HASH = "9e8844aa1a18bd21f5d601ecf9ba5655ac28ad17cb0266374b6e32094ed3b391"
FORECAST = OUT / "forecast.json"
FORECAST_HASH = "2c99e58a927edf7e1b4256e2b63d31b52c164b9991aa65a672d217806f0eb36d"


def endpoints(ball, digits):
    lo, hi = base.bounds(ball)
    return [base.outward_decimal(lo,digits), base.outward_decimal(hi,digits,upper=True)]


def sign(pair):
    lo, hi = map(Fraction,pair)
    assert lo <= hi
    return "positive" if lo > 0 else "negative" if hi < 0 else "unresolved"


def overlaps(left, right):
    return max(Fraction(left[0]),Fraction(right[0])) <= min(Fraction(left[1]),Fraction(right[1]))


def save(path, data, check):
    if path.exists() or check:
        if base.load(path) != data:
            raise ValueError(f"Replay differs from {path}")
    else:
        path.write_text(json.dumps(data, indent=2)+"\n")


def forecast(timings):
    ctx.prec = 256
    source = base.load(base.COUNT)
    assert source["prime_order"] == [2,3,5]
    rows = []
    for state in range(1,8):
        r = (interval(source["eigenvalue_intervals"][state-1])-real(Fraction(1,4))).sqrt()
        rbox = endpoints(r,8)
        a2 = interval(source["coefficient_intervals"][state-1][0])
        abox = endpoints(a2,2)
        start = time.perf_counter()
        kernel = mellin_kernel(interval(rbox))
        bare = endpoints(evaluate(kernel),10)
        one = endpoints(evaluate(kernel,interval(abox)),10)
        timings.append(dict(state=state,paired_seconds=time.perf_counter()-start))
        _, height_tail, coefficient_tail, gamma = kernel
        rows.append(dict(state=state,r=rbox,a2=abox,no_prime=bare,one_prime=one,
                         no_prime_sign=sign(bare),one_prime_sign=sign(one),
                         height_tail_in_slope=endpoints(8*height_tail/gamma,36)[1],
                         coefficient_tail_in_slope=endpoints(8*coefficient_tail/gamma,36)[1]))
        print("Mellin",state,bare,one,flush=True)
    return dict(protocol_sha256=PROTOCOL_HASH,geometry_sha256=base.digest(base.COUNT),rows=rows)


def contour_checks(timings):
    from height_current_spectrum import LOW
    from state8_twist3_contour import enclose, reference_inputs

    if base.digest(FORECAST) != FORECAST_HASH:
        raise ValueError("Forecast differs from the file sealed before reference access")
    ctx.prec = 320
    forecasts = base.load(FORECAST)["rows"]
    source = base.load(base.COUNT)
    published = base.load(LOW)["rows"]
    assert [row["nspec"] for row in published] == list(range(1,11))
    odd = [row for row in published if row["symmetry"] == 1]
    assert len(odd) == len(forecasts) == 7
    rows = []
    for prediction, row in zip(forecasts,odd):
        state = prediction["state"]
        label = row["maass_label"]
        assert label == f'1.0.1.{row["nspec"]}.1'
        ref_r, ref_primes = reference_inputs(row)
        geometric_r = (interval(source["eigenvalue_intervals"][state-1])-real(Fraction(1,4))).sqrt()
        assert ref_r.overlaps(geometric_r)
        assert ref_primes[2].overlaps(interval(source["coefficient_intervals"][state-1][0]))
        sparse_r = interval(prediction["r"])
        cases = (("no_prime",sparse_r,{}),("one_prime",sparse_r,{2:interval(prediction["a2"])}),
                 ("published",ref_r,ref_primes))
        results = {}
        costs = {"state":state}
        for case,r,primes in cases:
            start = time.perf_counter()
            result = enclose(r,primes)
            costs[case+"_seconds"] = time.perf_counter()-start
            results[case] = result
        timings.append(costs)
        reference = results["published"]["slope"]
        checks = {}
        for case in ("no_prime","one_prime"):
            matched = results[case]["slope"]
            checks[case] = dict(mellin_and_matched_contour=overlaps(prediction[case],matched),
                                mellin_and_published=overlaps(prediction[case],reference),
                                contour_and_published=overlaps(matched,reference))
        rows.append(dict(state=state,label=label,cases=results,overlaps=checks))
        print("Contour",state,{k:sign(v["slope"]) for k,v in results.items()},checks,flush=True)
    return dict(protocol_sha256=PROTOCOL_HASH,forecast_sha256=FORECAST_HASH,
                reference_sha256=base.digest(LOW),rows=rows)


def termwise_checks(timings, *, shift=12, analytic_r=False):
    from state8_twist3 import chi
    from state8_reflection_prime import degree_bound, smooth_coeff
    from state8_twist3_contour import NMAX, contour_nodes, dirichlet_tail, error_terms

    addendum = base.digest("twist3_cohort_contour_addendum.txt")
    assert addendum == "b21841629632752504106b3bf7d73bd7722747e8a800938d63ecdc8e68b9c31b"
    assert base.digest(FORECAST) == FORECAST_HASH
    contour_file = OUT/"contour.json"
    reference = base.load(contour_file)["rows"]
    ctx.prec = 320
    sigma = real(Fraction(1,2))+shift
    logs = {n:real(n).log() for n in range(1,NMAX+1) if chi(n)}
    factors = {n:chi(n)*real(n)**(-sigma) for n in logs}
    rows = []
    for prediction,ref in zip(base.load(FORECAST)["rows"],reference):
        state = prediction["state"]
        assert state == ref["state"]
        start = time.perf_counter()
        r = interval(prediction["r"])
        weights = {n:arb(0) for n in logs}
        norm = arb(0)
        for t,w,kernel in contour_nodes(r,shift=shift,analytic_r=analytic_r):
            norm += w*abs(kernel)
            for n,logn in logs.items():
                weights[n] += w*(kernel*acb(0,-t*logn).exp()).real
        quad,tail,scale = error_terms(r,shift=shift)
        beyond = norm*dirichlet_tail(shift=shift)
        cases = {}
        for case,primes in (("no_prime",{}),("one_prime",{2:interval(prediction["a2"])})):
            value = arb(0)
            unknown = arb(0)
            for n,weight in weights.items():
                coefficient = smooth_coeff(n,primes)
                signed_weight = weight*factors[n]
                if coefficient is None:
                    unknown += degree_bound(n)*abs(signed_weight)
                else:
                    value += coefficient*signed_weight
            bound = endpoints(scale*(value+arb(0,(unknown+beyond+quad+tail).upper())),10)
            cases[case] = dict(slope=bound,sign=sign(bound),
                               heldout_overlap=overlaps(bound,ref["cases"]["published"]["slope"]),
                               mellin_overlap=overlaps(bound,prediction[case]),
                               known_terms_interval=endpoints(scale*value,10),
                               unknown_radius_upper=endpoints(scale*unknown,10)[1])
        timings.append(dict(state=state,paired_seconds=time.perf_counter()-start))
        rows.append(dict(state=state,cases=cases,series_tail_radius=endpoints(scale*beyond,25)[1]))
        print("Termwise contour",state,{k:v["sign"] for k,v in cases.items()},flush=True)
    assert len(rows) == 7
    if shift == 12 and not analytic_r:
        parameters = dict(addendum_sha256=addendum)
    else:
        parameters = dict(baseline_addendum_sha256=addendum,shift=shift,analytic_r=analytic_r)
    return dict(**parameters,forecast_sha256=FORECAST_HASH,contour_sha256=base.digest(contour_file),rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["forecast","contour","termwise"])
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    if base.digest(PROTOCOL) != PROTOCOL_HASH:
        raise ValueError("Changed frozen protocol")
    OUT.mkdir(exist_ok=True)
    timings = []
    start = time.perf_counter()
    if args.stage == "forecast":
        result = forecast(timings)
        path = FORECAST
    elif args.stage == "contour":
        result = contour_checks(timings)
        path = OUT / "contour.json"
    else:
        result = termwise_checks(timings)
        path = OUT / "termwise.json"
    save(path,result,args.check)
    seconds = time.perf_counter()-start
    timing_path = OUT / (args.stage+"_timings.json")
    if not args.check and not timing_path.exists():
        save(timing_path,dict(stage=args.stage,total_seconds=seconds,rows=timings,
                              machine=platform.machine(),platform=platform.platform(),
                              python=platform.python_version(),python_flint=base.flint.__version__),False)
    print("Verified" if args.check else "Saved",path.name,f"({seconds:.2f} s)")


if __name__ == "__main__":
    main()
