"""Attribute state four's lower endpoint and replay the frozen contour comparison."""
import argparse
from fractions import Fraction
import platform
from time import perf_counter

import initial_packet_weights as base
from flint import arb, ctx
from height_current_spectrum import interval
from phase_published_modes import real
from state8_reflection_prime import degree_bound, smooth_coeff
from state8_twist3_contour import error_terms
from twist3_cohort import FORECAST, FORECAST_HASH, OUT, endpoints, save, termwise_checks
from verify_twist3_cohort import evaluate, mellin_kernel

PROTOCOL_HASH = "58a4484b16f43009a2e78d141777a72a1bf0ff7791a14abc724e67aa705fabd0"


def width(pair):
    lo, hi = map(Fraction,pair)
    return hi-lo


def subset(small, big):
    lo, hi = map(Fraction,small)
    left, right = map(Fraction,big)
    return left <= lo <= hi <= right


def budget(kernel, primes, reference):
    weights, height_tail, index_tail, gamma = kernel
    scale = 8/gamma
    known = arb(0)
    allowances = {}
    for n,weight in weights.items():
        coefficient = smooth_coeff(n,primes)
        if coefficient is None:
            allowances[n] = scale*degree_bound(n)*abs(weight)
        else:
            known += scale*weight*coefficient
    unknown = sum(allowances.values())
    tails = scale*(height_tail+index_tail)
    slope = known+arb(0,(unknown+tails).upper())
    return dict(slope=endpoints(slope,12),known=endpoints(known,12),
                other_net_from_reference=endpoints(interval(reference)-known,12),
                unknown_radius=endpoints(unknown,12),tail_radius_upper=endpoints(tails,24)[1],
                unknown_by_index={str(n):endpoints(v,14) for n,v in allowances.items()})


def attribution():
    ctx.prec = 256
    geometry = base.load(base.COUNT)
    forecasts = base.load(FORECAST)["rows"]
    references = base.load(OUT/"contour.json")["rows"]
    assert geometry["prime_order"] == [2,3,5]
    rows = []
    for row, ref in zip(forecasts,references):
        prediction = row["one_prime"]
        reference = ref["cases"]["published"]["slope"]
        assert row["state"] == ref["state"] and subset(reference,prediction)
        gap = [Fraction(x)-Fraction(prediction[0]) for x in reference]
        rows.append(dict(state=row["state"],reference=reference,forecast=prediction,
                         width=str(width(prediction)),lower_gap=[str(v) for v in gap]))
    by_value = sorted(rows,key=lambda x:Fraction(x["reference"][0]))
    by_gap = sorted(rows,key=lambda x:Fraction(x["lower_gap"][0]))
    for order, key in ((by_value,"reference"),(by_gap,"lower_gap")):
        assert all(Fraction(a[key][1]) < Fraction(b[key][0]) for a,b in zip(order,order[1:]))
    ranks = dict(derivative=[x["state"] for x in by_value],lower_gap=[x["state"] for x in by_gap],
                 width=[x["state"] for x in sorted(rows,key=lambda x:Fraction(x["width"]))])

    row, reference = forecasts[3], rows[3]["reference"]
    geometric_r = (interval(geometry["eigenvalue_intervals"][3])-real(Fraction(1,4))).sqrt()
    geometric_a2, _, geometric_a5 = map(interval,geometry["coefficient_intervals"][3])
    crossed = {}
    for r_label,r in (("coarse",interval(row["r"])),("geometry",geometric_r)):
        kernel = mellin_kernel(r)
        for a_label,a2 in (("coarse",interval(row["a2"])),("geometry",geometric_a2)):
            result = endpoints(evaluate(kernel,a2),10)
            assert subset(reference,result)
            crossed[r_label+"_r_"+a_label+"_a2"] = result
        if r_label == "coarse":
            coarse_a2 = interval(row["a2"])
            one = budget(kernel,{2:coarse_a2},reference)
            two = budget(kernel,{2:coarse_a2,5:geometric_a5},reference)
            assert subset(reference,one["slope"]) and subset(reference,two["slope"])
    assert crossed["coarse_r_coarse_a2"] == row["one_prime"]
    return dict(cohort=rows,ascending_rank=ranks,state=4,coarse_r=row["r"],coarse_a2=row["a2"],
                geometric_r=endpoints(geometric_r,16),geometric_a2=geometry["coefficient_intervals"][3][0],
                geometric_a5=geometry["coefficient_intervals"][3][2],crossed=crossed,
                coarse_budget=one,coarse_plus_geometric_a5=two)


def contours(timing):
    original = base.load(OUT/"termwise.json")
    forecasts = base.load(FORECAST)["rows"]
    references = base.load(OUT/"contour.json")["rows"]
    runs = {}
    for shift in (12,4):
        for analytic_r in (False,True):
            name = f"shift{shift}_"+("analytic" if analytic_r else "direct")
            costs = []
            start = perf_counter()
            run = termwise_checks(costs,shift=shift,analytic_r=analytic_r)
            timing[name] = dict(seconds=perf_counter()-start,rows=costs)
            if name == "shift12_direct":
                assert run == original
            for row,forecast,ref in zip(run["rows"],forecasts,references):
                quad,tail,scale = error_terms(interval(forecast["r"]),shift=shift)
                row["quadrature_radius_upper"] = endpoints(scale*quad,40)[1]
                row["height_tail_radius_upper"] = endpoints(scale*tail,52)[1]
                for case in row["cases"].values():
                    assert case["heldout_overlap"] and case["mellin_overlap"]
                    case["contains_reference"] = subset(ref["cases"]["published"]["slope"],case["slope"])
                    case["known_halfwidth"] = str(width(case["known_terms_interval"])/2)
                    case["width"] = str(width(case["slope"]))
            runs[name] = run["rows"]
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("attribution","contours"))
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    assert base.digest("twist3_conditioning_protocol.txt") == PROTOCOL_HASH
    assert base.digest(FORECAST) == FORECAST_HASH
    start = perf_counter()
    timing = {}
    result = attribution() if args.stage == "attribution" else contours(timing)
    record = dict(protocol_sha256=PROTOCOL_HASH,forecast_sha256=FORECAST_HASH,
                  reference_sha256=base.digest(OUT/"contour.json"),
                  geometry_sha256=base.digest(base.COUNT),result=result)
    path = OUT/("conditioning_"+args.stage+".json")
    save(path,record,args.check)
    timing["total_seconds"] = perf_counter()-start
    timing.update(machine=platform.machine(),python=platform.python_version(),python_flint=base.flint.__version__)
    timing_path = OUT/("conditioning_"+args.stage+"_timings.json")
    if not args.check and not timing_path.exists():
        save(timing_path,timing,False)
    print(path.name, f"{timing['total_seconds']:.2f} seconds",flush=True)


if __name__ == "__main__":
    main()
