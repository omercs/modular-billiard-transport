"""Freeze a geometric forecast for a_11, then separately validate its archived holdout."""
import argparse
from fractions import Fraction as F
import json
from math import isqrt

import initial_packet_weights as base
from flint import arb, arb_mat, ctx
from height_current import symmetric
from height_current_spectrum import interval, out, write_or_check
from phase_published_modes import real
from state8_reflection_prime import degree_bound, geometry, kernel, predict, smooth_coeff, tail, YS

OUT = base.ROOT / "results_eighth_height8"
FORECAST = OUT / "reflection_prime11_forecast.json"
EXTENDED = OUT / "reflection_prime11_heights.json"
HEIGHT_PROTOCOL = "state8_prime11_height_protocol.txt"
VALIDATION = OUT / "reflection_prime11_validation.json"
PROTOCOL = "state8_prime11_protocol.txt"
SINGLE = [F(3,2), F(7,4), F(2)]
DESIGNS = {f"single_{y}": ([y], []) for y in SINGLE}
DESIGNS.update(pair=([SINGLE[0], SINGLE[-1]], [7]),
               four=([F(3,2) + F(j,6) for j in range(4)], [7,13,17]),
               six=([F(3,2) + F(j,10) for j in range(6)], [7,13,17,19,23]))


def intersect(boxes):
    lo, hi = max(F(b[0]) for b in boxes), min(F(b[1]) for b in boxes)
    return base.display((lo, hi))


def prior_seven():
    # Recompute the prediction without opening the old published holdout.
    ctx.prec = 320
    r, primes = geometry()
    predictions = [predict(r,primes,y,24)[1]["prediction"] for y in YS]
    prior = intersect(predictions)
    saved = base.load(OUT/"reflection_prime7.json")
    assert prior == saved["intersection"] and prior == intersect(
        [v["prediction"] for v in saved["tests"]["24"].values()])
    return prior


def factors(cut, primes):
    """(remaining prime, 2/3/5-smooth cofactor coefficient) for each index."""
    group = []
    assert 11 <= cut < 7**2
    for n in range(1,cut+1):
        q=n
        for p in primes:
            while q%p==0:
                q//=p
        assert q==1 or (q>=7 and all(q%d for d in range(2,isqrt(q)+1)))
        group.append((q, smooth_coeff(n//q,primes)))
    return group


def columns(weights, group):
    result={}
    for w,(q,a) in zip(weights,group):
        result[q]=result.get(q,arb(0))+w*a
    return result


def reflection_row(y, r, cut):
    s=real(y)
    def term(n,z):
        return z*z.sqrt()*kernel(2*arb.pi()*n*z,r)
    line=[n*(term(n,s)+term(n,1/s)) for n in range(1,cut+1)]
    far=sum(z*z.sqrt()*tail(cut+1,z) for z in (s,1/s))
    return line,far


def estimate(ys, cancel, records, group, prior, weights=None):
    # A mid-point solve only chooses weights. The enclosures below verify the
    # full expression directly, including the residuals of canceled columns.
    if weights is None:
        midpoint=[columns([w.mid() for w in records[y][0]],[(q,c.mid()) for q,c in group]) for y in ys]
        selection=[11]+cancel
        matrix=arb_mat([[col[q].mid() for col in midpoint] for q in selection])
        weights=matrix.solve(arb_mat([[int(q==11)] for q in selection])).mid().entries()
    raw=[sum(w*records[y][0][n] for y,w in zip(ys,weights)) for n in range(len(group))]
    coeff=columns(raw,group)
    denominator=coeff[11]
    details=dict(heights=list(map(str,ys)),canceled=cancel,
                 dyadic_weights=[str(base.bounds(w)[0]) for w in weights],
                 denominator=out(denominator))
    if denominator.contains(0):
        return dict(**details,informative=False)
    seven=coeff[7]/denominator
    unknown={q:abs(c/denominator)*degree_bound(q) for q,c in coeff.items() if q not in (1,7,11)}
    rest=sum(unknown.values())+sum(abs(w)*records[y][1] for w,y in zip(weights,ys))/abs(denominator)
    def bound(a7):
        center=-(coeff[1]+coeff[7]*a7.mid())/denominator
        inherited=abs(seven)*abs(a7-a7.mid())
        box=center+symmetric((inherited+rest).upper())
        return out(box),dict(known_and_kernel=out(center.rad())[1],inherited_7=out(inherited)[1],
                other_primes=out(sum(unknown.values()))[1],
                beyond_cutoff=out(sum(abs(w)*records[y][1] for w,y in zip(weights,ys))/abs(denominator))[1])
    prediction,budget=bound(prior)
    no_prior,control_budget=bound(symmetric(degree_bound(7).upper()))
    return dict(**details,informative=True,forecast=prediction,radius_budget=budget,
                no_prior=no_prior,no_prior_budget=control_budget,
                largest_unknown_prime=max(unknown,key=lambda q:unknown[q].upper()),
                unknown_by_prime={q:out(v)[1] for q,v in unknown.items()})


def compute_designs(designs,prior):
    sets={}
    baseline=out(symmetric(degree_bound(11).upper()))
    joint,without_prior=[baseline],[baseline]
    for bits,cut in ((320,36),(448,48)):
        ctx.prec=bits
        r,primes=geometry()
        group=factors(cut,primes)
        rows={y:reflection_row(y,r,cut) for y in sorted({y for ys,_ in designs.values() for y in ys})}
        cases={}
        for name,(ys,cancel) in designs.items():
            case=estimate(ys,cancel,rows,group,interval(prior))
            cases[name]=case
            if case["informative"]:
                joint.append(case["forecast"])
                without_prior.append(case["no_prior"])
        sets[str(cut)]=dict(bits=bits,cases=cases)
    return sets,baseline,intersect(joint),intersect(without_prior)


def forecast():
    prior=prior_seven()
    sets,baseline,joint,without_prior=compute_designs(DESIGNS,prior)
    return dict(state=8,target=11,inputs=dict(geometry=base.digest(base.COUNT),
                protocol=base.digest(PROTOCOL),prior_7=prior),degree_control=baseline,
                runs=sets,intersection=joint,no_prior_intersection=without_prior)


def sensitivity(data):
    def width(case):
        lo,hi=map(F,case["forecast"])
        return hi-lo
    choices=[(cut,run,case_name,case) for cut,run in data["runs"].items()
             for case_name,case in run["cases"].items() if case["informative"]]
    cut,run,name,case=min(choices,key=lambda entry:width(entry[3]))
    ctx.prec=run["bits"]
    r,primes=geometry()
    center={p:a.mid() for p,a in primes.items()}
    ys=list(map(F,case["heights"]))
    weights=[real(F(w)) for w in case["dyadic_weights"]]
    tests=[("frequency",r,center)]+[(f"a_{p}",r.mid(),{**center,p:a}) for p,a in primes.items()]
    radii={}
    for label,frequency,parameters in tests:
        records={y:reflection_row(y,frequency,int(cut)) for y in ys}
        row=estimate(ys,case["canceled"],records,factors(int(cut),parameters),
                     interval(data["inputs"]["prior_7"]),weights=weights)
        radii[label]=row["radius_budget"]["known_and_kernel"]
    return dict(case=name,cut=cut,heights=case["heights"],one_at_a_time_known_part_radii=radii)


def higher_heights():
    primary=base.load(FORECAST)
    digest=base.digest(FORECAST)
    assert "SHA-256 "+digest in (base.ROOT/HEIGHT_PROTOCOL).read_text()
    designs={}
    for start in (F(2),F(5,2)):
        for label in ("four","six"):
            _,cancel=DESIGNS[label]
            ys=[start+F(j,2*len(cancel)) for j in range(len(cancel)+1)]
            designs[f"{label}_from_{start}"]=(ys,cancel)
    prior=primary["inputs"]["prior_7"]
    sets,baseline,joint,no_prior=compute_designs(designs,prior)
    data=dict(state=8,target=11,inputs=dict(prior_7=prior,primary_forecast_sha256=digest,
              height_protocol=base.digest(HEIGHT_PROTOCOL)),runs=sets,degree_control=baseline,
              secondary_only=joint,intersection=intersect([primary["intersection"],joint]),
              no_prior_intersection=intersect([primary["no_prior_intersection"],no_prior]))
    data["sensitivity"]={"primary":sensitivity(primary),"secondary":sensitivity(data)}
    return data


def validate(data, extended):
    # No reference import or coefficient access on the forecast execution path.
    from phase_published_modes import RECORDS
    row=next(row for row in base.load(RECORDS)["rows"] if row["nspec"]==11)
    assert row["maass_label"]=="1.0.1.11.1" and row["symmetry"]==1
    r,_=geometry()
    rc,dr=F(row["r"]),F(row["dr"])
    assert max(rc-dr,base.bounds(r)[0])<=min(rc+dr,base.bounds(r)[1])
    c=F(row["coeffs"].strip("{}").split(",")[10])
    e=F(row["errs"].strip("{}").split(",")[10])
    assert e>=0
    def contains(bounds):
        return F(bounds[0])<=c-e<=c+e<=F(bounds[1])
    checks={stage+":"+cut+":"+name:contains(case["forecast"])
            for stage,source in (("primary",data),("secondary",extended))
            for cut,run in source["runs"].items() for name,case in run["cases"].items()
            if case["informative"]}
    return dict(forecast_sha256=base.digest(FORECAST),extended_sha256=base.digest(EXTENDED),
                reference_sha256=base.digest(RECORDS),label=row["maass_label"],held_out=base.display((c-e,c+e)),
                all_rows_contain_reference=all(checks.values()),row_checks=checks,
                intersection_contains_reference=contains(data["intersection"]),
                extended_intersection_contains_reference=contains(extended["intersection"]),
                degree_only_control_contains_reference=all(contains(src["no_prior_intersection"]) for src in (data,extended)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("forecast","heights","validate"))
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    if args.stage!="validate":
        result=forecast() if args.stage=="forecast" else higher_heights()
        # Stringify the per-prime integer keys exactly as JSON serializes them.
        result=json.loads(json.dumps(result))
        write_or_check(FORECAST if args.stage=="forecast" else EXTENDED,result,args.check)
        print("Forecast",result["intersection"],"without previous a7",result["no_prior_intersection"])
    else:
        ctx.prec=320
        result=validate(base.load(FORECAST),base.load(EXTENDED))
        write_or_check(VALIDATION,result,args.check)
        print("Reference",result["held_out"],"all rows passed",result["all_rows_contain_reference"])


if __name__=="__main__":
    main()
