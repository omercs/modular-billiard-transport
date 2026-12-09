"""Certified two-line current balance against independent spatial integration."""
import argparse
from fractions import Fraction as F

import initial_packet_weights as base
from flint import acb, arb, ctx
from check_height_current import intersection, subtract
from height_current import (
    Detector,TIMES,apply,dot,forty_tail,initial_cap_mass,initial_flux,initial_region_charge,
    packet,region_charge,root_upper,
)
from height_current_spectrum import DIR as LOWER_DIR, EXT, H, interval, out, write_or_check
from phase_published_modes import real
from two_detector_strip import DEST, UPPER, trace_file

NAMES=("original","toward","away")


def load_lines(folder,higher,control):
    data=base.load(folder/trace_file(False,control))
    if higher:
        additional=base.load(folder/trace_file(True,control))
        data["modes"]+=additional["modes"]
        data["next_r_lower"]=additional["next_r_lower"]
    return data


def line_integrals(lower,upper,c,time):
    fa,fb=arb(0),arb(0)
    for i in range(len(c)):
        for j in range(i+1,len(c)):
            beat=lower.r[j]-lower.r[i]
            kernel=(acb(0,real(time)*beat).exp()-1)/acb(0,beat)
            term=-(c[i].conjugate()*c[j]*kernel).imag
            fa+=lower.w[i][j]*term
            fb+=upper.w[i][j]*term
    return fa,fb


def case(higher,control):
    ctx.prec=320
    ld=load_lines(LOWER_DIR,higher,control)
    ud=load_lines(DEST,higher,control)
    assert F(ld["height"])==H and F(ud["height"])==UPPER
    lower,upper=Detector(ld),Detector(ud)
    n=len(lower.rows)
    for l,u in zip(lower.rows,upper.rows):
        assert (l["mode"],l["r"],l["plain"],l["phase"])==(u["mode"],u["r"],u["plain"],u["phase"])
    stripfile="strip_control.json" if control else "strip.json"
    volume=base.load(DEST/stripfile)
    gram=[[interval(volume["gram_lower"][max(i,j)][min(i,j)]) for j in range(n)] for i in range(n)]
    differences=[]
    for i in range(n):
        for j in range(i+1):
            delta=gram[i][j]-(lower.b[i][j]-upper.b[i][j])
            assert delta.contains(0),(i,j,delta)
            differences.append(abs(delta).upper())
    summary=forty_tail(upper,F(ud["next_r_lower"])) if higher else base.load(EXT)["summary"]
    suffix=("_higher" if higher else "")+("_control" if control else "")
    prior=base.load(LOWER_DIR/("current"+suffix+".json"))
    mass=initial_cap_mass(H)-initial_cap_mass(UPPER)
    assert mass==F(59123,131072)
    assert initial_cap_mass(UPPER)==F(6413,131072)
    assert [initial_flux(UPPER,name) for name in NAMES]==[0,F(178605,32768),-F(178605,32768)]
    result={}
    for name in NAMES:
        key="plain" if name=="original" else "phase"
        def coefficient(p):
            z=acb(*(interval(v) for v in p))
            return z.conjugate() if name=="away" else z
        c=[coefficient(row[key]) for row in lower.rows]
        d=[coefficient(row[key]) for row in volume["partial_overlaps"][:n]]
        for i,v in enumerate(d):
            capdiff=coefficient(lower.rows[i][key+"_cap"])-coefficient(upper.rows[i][key+"_cap"])
            assert v.overlaps(capdiff)
        rc=[r*v for r,v in zip(lower.r,c)]
        T,m1,m2=(interval(summary[key]["final"][k]) for k in
                 ("remaining_spatial","remaining_frequency_first_moment","remaining_frequency_second_moment"))
        norm=sum(r*abs(v)**2 for r,v in zip(lower.r,c))+m1
        carrier=arb(35) if n==20 else (m1.lower()/T.upper()).mid()
        ve=root_upper(m2-2*carrier*m1+carrier**2*T)
        slab0=initial_region_charge(mass,c,d,rc,carrier,ve)
        finite0=dot(c,apply(gram,rc)).real
        upper_packet=packet(upper,summary,name,UPPER)
        old_samples=prior["packets"][name]["samples"]
        samples=[]
        for t,ur,lr in zip(TIMES,upper_packet["samples"],old_samples):
            assert str(t)==ur["time"]==lr["time"]
            v=[z*acb(0,r*real(t)).exp() for r,z in zip(lower.r,c)]
            rv=[r*z for r,z in zip(lower.r,v)]
            finiteqt,fullqt=region_charge(gram,v,rv,carrier,ve,T,m1,m2)
            finite_delta=finiteqt-finite0 if t else arb(0)
            direct=(fullqt-slab0)/norm if t else arb(0)
            fa,fb=line_integrals(lower,upper,c,t)
            assert (fa/norm).overlaps(interval(lr["transport"+str(n)]))
            assert (fb/norm).overlaps(interval(ur["transport"+str(n)]))
            net_raw=fa-fb
            # Cancel before dividing. Both routes share one true full charge.
            residual=(net_raw-finite_delta)/norm
            assert residual.contains(0),(name,t,residual)
            cap_net=subtract(lr["transport"],ur["transport"])
            finite=intersection(out(net_raw/norm),out(finite_delta/norm))
            full=intersection(cap_net,out(direct))
            samples.append(dict(time=str(t),upper=ur,strip_finite=finite,
                                finite_residual=out(residual),boundary_all=cap_net,
                                volume_all=out(direct),strip_all=full,
                                strip_correction=subtract(full,finite),
                                absolute_strip_charge=out(fullqt/norm if t else slab0/norm)))
        result[name]=samples
    return dict(cutoff=n,control=control,comparisons=n*(n+1)//2,
                max_gram_defect=out(max(differences))[1],packets=result,
                sources={str(p.relative_to(base.ROOT)):base.digest(p) for p in
                         [DEST/stripfile,LOWER_DIR/("current"+suffix+".json")]+
                         [p/trace_file(h,control) for p in (LOWER_DIR,DEST) for h in
                          ((False,True) if higher else (False,))]})


def merged_observable(finite20,finite40,all_bounds,tail_bounds):
    twenty=intersection(*finite20)
    forty=intersection(*finite40)
    full=intersection(*all_bounds)
    return dict(twenty=twenty,forty=forty,all_modes=full,
                omitted_above_twenty=intersection(*tail_bounds,subtract(full,twenty)))


def compare(cases):
    lower=base.load(LOWER_DIR/"comparison.json")
    packets={}
    largest_residual=F(0)
    for name in NAMES:
        samples=[]
        for i,t in enumerate(TIMES):
            rows=[s["packets"][name][i] for s in cases]
            p,c,h,k=rows
            r=dict(time=str(t),lower=lower["packets"][name][i])
            for kind in ("J","transport"):
                err="J_minus_J20" if kind=="J" else "transport_minus_20"
                r["upper_"+kind]=merged_observable(
                    [z["upper"][kind+"20"] for z in (p,c)],[z["upper"][kind+"40"] for z in (h,k)],
                    [z["upper"][kind] for z in rows],[z["upper"][err] for z in (p,c)])
            r["storage"]=merged_observable([z["strip_finite"] for z in (p,c)],
                        [z["strip_finite"] for z in (h,k)],[z["strip_all"] for z in rows],
                        [z["strip_correction"] for z in (p,c)])
            r["two_line_all"]=intersection(*(z["boundary_all"] for z in rows),
                               subtract(r["lower"]["transport"]["all_modes"],r["upper_transport"]["all_modes"]))
            r["direct_volume_all"]=intersection(*(z["volume_all"] for z in rows))
            r["storage"]["all_modes"]=intersection(r["storage"]["all_modes"],r["two_line_all"],r["direct_volume_all"])
            r["storage"]["omitted_above_twenty"]=intersection(r["storage"]["omitted_above_twenty"],
                            subtract(r["storage"]["all_modes"],r["storage"]["twenty"]))
            r["absolute_strip_charge"]=intersection(*(z["absolute_strip_charge"] for z in rows))
            r["finite_balance"]={str(n):intersection(*(z["finite_residual"] for z in subset))
                                 for n,subset in ((20,(p,c)),(40,(h,k)))}
            for z in rows:
                largest_residual=max(largest_residual,*map(abs,map(F,z["finite_residual"])))
            samples.append(r)
        packets[name]=samples
    return dict(heights=["3/2","7/4"],times=list(map(str,TIMES)),initial_spatial_slab_mass=str(initial_cap_mass(H)-initial_cap_mass(UPPER)),
                largest_abs_finite_residual_each_grid=str(largest_residual),
                packets=packets,lower_result_sha256=base.digest(LOWER_DIR/"comparison.json"))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    cases=[case(higher,control) for higher in (False,True) for control in (False,True)]
    write_or_check(DEST/"balance_checks.json",cases,args.check)
    result=compare(cases)
    write_or_check(DEST/"comparison.json",result,args.check)
    print("Verified both fluxes and direct strip charge for all samples, packets, grids and cutoffs.")
    print("Maximum absolute finite-mode residual bound:",result["largest_abs_finite_residual_each_grid"])
