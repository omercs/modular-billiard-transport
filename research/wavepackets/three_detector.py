"""Certified cap charge, click probability and strip balance at three heights."""
import argparse
from fractions import Fraction as F

import initial_packet_weights as base
from flint import acb, arb, ctx
from check_height_current import intersection, subtract
from height_current import (Detector, TIMES, apply, dot, initial_cap_mass,
                           initial_region_charge, length2, region_charge, root_upper, symmetric, tail_traces)
from height_current_spectrum import DIR as LOWER, EXT, H, HIGH, LOW, interval, normalized_trace, out, write_or_check
from packet_binary_readout import cap_click
from packet_scattering import PACKETS, amplitudes, evolve, published
from phase_published_modes import RECORDS, around, real
from two_detector_balance import line_integrals, load_lines
from two_detector_strip import DEST as UPPER_DIR, UPPER, trace_file, volume

MID = F(13,8)
HEIGHTS = (H,MID,UPPER)
OUT = base.ROOT/"results_three_detector"
PROTOCOL = "three_detector_protocol.txt"


def strip_path(i,control):
    return OUT/(("lower","upper")[i]+"_strip"+("_control" if control else "")+".json")


def midpoint_rows(lower,upper,strips):
    rows = []
    for i,(left,right,record) in enumerate(zip(lower,upper,published())):
        assert left["label"] == right["label"] == record["maass_label"]
        assert all(left[k] == right[k] for k in ("r","plain","phase"))
        n = len(right["u"])
        assert len(left["u"]) == n
        r = around(record["r"],record["dr"])
        u,dy,e0,e1 = normalized_trace(record,r,n,interval(right["norm_raw"]),MID)
        sub = [interval(s["gram_lower"][i][i]) for s in strips]
        cap = (interval(left["cap"])-sub[0]).intersection(interval(right["cap"])+sub[1])
        row = dict(right,cap=out(cap),u=u,dy=dy,u_tail_sup=e0,dy_tail_sup=e1)
        for key in ("plain","phase"):
            z = [s["partial_overlaps"][i][key] for s in strips]
            row[key+"_cap"] = [out((interval(left[key+"_cap"][j])-interval(z[0][j])).intersection(
                                  interval(right[key+"_cap"][j])+interval(z[1][j]))) for j in (0,1)]
        rows.append(row)
    assert len(rows)==len(lower)==len(upper)
    return rows


def matrix(witness,n):
    gram = witness["gram_lower"]
    return [[interval(gram[max(i,j)][min(i,j)]) for j in range(n)] for i in range(n)]


def current_remainder(det,h,c,T,m2,m4):
    """Uniform in time bound on the omitted boundary current, before normalization."""
    field, derivative = tail_traces(T,m2,m4,h)
    low_field = sum(abs(z)*(root_upper(sum(u*u for u in row))/2+e)
                    for z,row,e in zip(c,det.u,det.e0))
    low_derivative = sum(abs(z)*(root_upper(sum(d*d for d in row))/2+e)
                         for z,row,e in zip(c,det.dy,det.e1))
    return low_field*derivative+low_derivative*field+field*derivative


def packet_case(name,detectors,grams,strips,budget):
    r = detectors[0].r
    c = amplitudes(detectors[0].rows,name)
    rc = [f*z for f,z in zip(r,c)]
    T,m1,m2 = (interval(budget[k]) for k in ("remaining_spatial","remaining_frequency_first_moment",
                                             "remaining_frequency_second_moment"))
    low_norm = sum(f*abs(z)**2 for f,z in zip(r,c))
    norm = low_norm+m1
    theta = (m1/norm).intersection(interval(budget["remaining_conserved"]))
    assert norm>0 and theta>0 and theta<1
    m4 = interval(budget["remaining_frequency_fourth_moment"])
    current_errors = [current_remainder(det,h,c,T,m2,m4) for det,h in zip(detectors,HEIGHTS)]
    beta = arb(35) if len(r)==20 else (m1.lower()/T.upper()).mid()
    err = root_upper(m2-2*beta*m1+beta**2*T)
    initial_caps = [initial_region_charge(initial_cap_mass(h),c,amplitudes(det.rows,name,cap=True),
                                          rc,beta,err) for h,det in zip(HEIGHTS,detectors)]
    initial_strips = []
    for i,strip in enumerate(strips):
        mass = initial_cap_mass(HEIGHTS[i])-initial_cap_mass(HEIGHTS[i+1])
        d = amplitudes(strip["partial_overlaps"][:len(r)],name)
        initial_strips.append(initial_region_charge(mass,c,d,rc,beta,err))
    low_initial = [dot(c,apply(gram,rc)).real for gram in grams]
    results = []
    for t in TIMES:
        v = evolve(c,r,t)
        rv = [f*z for f,z in zip(r,v)]
        l = [f.sqrt()*z/low_norm.sqrt() for f,z in zip(r,v)]
        assert length2(l).contains(1)
        caps = []
        for det,q0 in zip(detectors,initial_caps):
            _,qt = region_charge(det.b,v,rv,beta,err,T,m1,m2)
            if not t:
                qt = qt.intersection(q0)
            caps.append(dict(charge=out(qt/norm),click=cap_click(det,l,theta),
                             transfer=out((qt-q0)/norm if t else arb(0))))
        slabs = []
        for i,gram in enumerate(grams):
            low,qt = region_charge(gram,v,rv,beta,err,T,m1,m2)
            q0 = initial_strips[i]
            fa,fb = line_integrals(detectors[i],detectors[i+1],c,t)
            net = fa-fb
            trace_only = out((net+symmetric(real(t)*(current_errors[i]+current_errors[i+1])))/norm)
            low_change = low-low_initial[i] if t else arb(0)
            residual = (net-low_change)/norm
            assert residual.contains(0),(name,t,i,residual)
            direct = out((qt-q0)/norm if t else arb(0))
            boundary = intersection(trace_only,subtract(caps[i]["transfer"],caps[i+1]["transfer"]))
            slabs.append(dict(finite_residual=out(residual),finite_net_flux=out(net/norm),
                              direct_volume_change=direct,trace_only_net=trace_only,boundary_change=boundary,
                              change=intersection(direct,boundary),
                              charge=out((qt if t else qt.intersection(q0))/norm)))
        results.append(dict(time=str(t),caps=caps,strips=slabs))
    return results


def grid(control):
    ctx.prec = 384
    lo = load_lines(LOWER,True,control)["modes"]
    hi = load_lines(UPPER_DIR,True,control)["modes"]
    strips = [base.load(strip_path(i,control)) for i in range(2)]
    whole = base.load(UPPER_DIR/("strip_control.json" if control else "strip.json"))
    assert [s["heights"] for s in strips] == [[str(H),str(MID)],[str(MID),str(UPPER)]]
    mid = midpoint_rows(lo,hi,strips)
    grams = [matrix(s,40) for s in strips]
    whole_gram = matrix(whole,40)
    for name in ("plain","phase"):
        for i in range(40):
            for j in range(2):
                parts = sum(interval(s["partial_overlaps"][i][name][j]) for s in strips)
                assert parts.overlaps(interval(whole["partial_overlaps"][i][name][j]))
    cases = []
    for n in (20,40):
        dets = [Detector({"modes":rows[:n]}) for rows in (lo,mid,hi)]
        for i in range(n):
            for j in range(i+1):
                assert (grams[0][i][j]+grams[1][i][j]).overlaps(whole_gram[i][j])
                for k in (0,1):
                    assert grams[k][i][j].overlaps(dets[k].b[i][j]-dets[k+1].b[i][j])
        if n==20:
            budgets = {k:v["final"] for k,v in base.load(EXT)["summary"].items()}
        else:
            budgets = base.load(LOWER/("current_higher"+("_control" if control else "")+".json"))["remaining_moments"]
        block = [[row[:n] for row in g[:n]] for g in grams]
        cases.append(dict(cutoff=n,control=control,packets={
            name:packet_case(name,dets,block,strips,budgets[key]) for name,key in PACKETS.items()}))
    return cases


def compare():
    cases = grid(False)+grid(True)
    old = base.load("results_packet_scattering/comparison.json")
    full_strip = base.load(UPPER_DIR/"comparison.json")
    click = base.load("results_packet_scattering/binary_readout.json")["packets"]["full_probabilities"]
    packets = {}
    largest = [F(0),F(0)]
    for name in PACKETS:
        samples = []
        for j,t in enumerate(TIMES):
            rows = [case["packets"][name][j] for case in cases]
            assert all(row["time"]==str(t) for row in rows)
            caps = [{key:intersection(*(row["caps"][k][key] for row in rows))
                     for key in ("charge","click","transfer")} for k in range(3)]
            archived = old["packets"][name][old["times"].index(str(t))]
            for k,tag in ((0,"lower"),(2,"upper")):
                for key,source in (("charge","all_charge"),("transfer","all_transfer")):
                    caps[k][key] = intersection(caps[k][key],archived[tag][source])
            if t==F(1,2):
                caps[2]["click"] = intersection(caps[2]["click"],click[name]["cap"])
            # Positivity of D_low-D_high orders the click probabilities.
            assert all(F(a["click"][1])>=F(b["click"][0]) for a,b in zip(caps,caps[1:]))
            slabs = []
            for k in range(2):
                witnesses = [row["strips"][k] for row in rows]
                direct = intersection(*(x["direct_volume_change"] for x in witnesses))
                trace_only = intersection(*(x["trace_only_net"] for x in witnesses))
                boundary = intersection(subtract(caps[k]["transfer"],caps[k+1]["transfer"]),
                                        *(x["boundary_change"] for x in witnesses))
                charge = intersection(subtract(caps[k]["charge"],caps[k+1]["charge"]),
                                      *(x["charge"] for x in witnesses))
                for x in witnesses:
                    largest[k] = max(largest[k],*map(abs,map(F,x["finite_residual"])))
                slabs.append(dict(boundary_change=boundary,trace_only_net=trace_only,direct_volume_change=direct,
                                  change=intersection(direct,boundary),charge=charge))
            whole = full_strip["packets"][name][j]
            assert whole["time"]==str(t)
            for key,archived_pair in (("change",whole["storage"]["all_modes"]),("charge",whole["absolute_strip_charge"])):
                sums = [sum(F(s[key][i]) for s in slabs) for i in (0,1)]
                intersection(sums,archived_pair)
            samples.append(dict(time=str(t),caps=caps,strips=slabs))
        packets[name] = samples
    for k in range(3):
        for field in ("charge","click"):
            intersection(packets["toward"][0]["caps"][k][field],packets["away"][0]["caps"][k][field])
    files = [PROTOCOL,LOW,HIGH,RECORDS,EXT,UPPER_DIR/"comparison.json",
             "results_packet_scattering/comparison.json","results_packet_scattering/binary_readout.json"]
    for control in (False,True):
        files += [strip_path(i,control) for i in range(2)]
        files += [folder/trace_file(h,control) for folder in (LOWER,UPPER_DIR) for h in (False,True)]
        files += [LOWER/("current_higher"+("_control" if control else "")+".json"),
                  UPPER_DIR/("strip_control.json" if control else "strip.json")]
    return dict(heights=list(map(str,HEIGHTS)),times=list(map(str,TIMES)),packets=packets,
                largest_abs_finite_residual_per_strip=list(map(str,largest)),cases=cases,
                sources={str((base.ROOT/f).relative_to(base.ROOT)):base.digest(f) for f in files})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("lower","upper","compare"))
    parser.add_argument("--control",action="store_true")
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.stage == "compare":
        result = compare()
        path = OUT/"comparison.json"
    else:
        i = ("lower","upper").index(args.stage)
        result = volume(args.control,HEIGHTS[i],HEIGHTS[i+1])
        path = strip_path(i,args.control)
    write_or_check(path,result,args.check)
    print(path.name,"verified" if args.check else "saved",flush=True)


if __name__ == "__main__":
    main()
