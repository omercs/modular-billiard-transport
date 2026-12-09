"""Check individual omitted-mode bounds, physical residuals and matched control runs."""
import argparse
from fractions import Fraction as F
import hashlib
from math import log
from pathlib import Path
from statistics import median

from flint import acb, arb, ctx
from audit_state8_fourier_bounds import divisor_sum, independent_kernel
from check_state8_fixed_walls import ball, public_record
from check_state8_fourier_refinement import contains, decimal_interval, load, tail
from run_state8_split_tail import ORDERS, ROOT, save
from state8_fixed_walls import endpoints
from state8_fourier_interval import bounds, real

CASES = {"A":(20,"original"), "B":(20,"individual"), "C":(20,"wall_sine"), "D":(22,"original")}
QUANTITIES = ("lambda","a5")
WALLS = [F(2*j+1,88) for j in range(22)]


def analytic_parts(pos,u,q,case):
    nfit,policy=CASES[case]
    if policy=="original":
        return [tail(q,u,nfit)]
    root=(arb.pi()/(2*u)).sqrt()
    x=real(pos)
    parts=[]
    for n,sigma in ((21,32),(22,36)):
        assert divisor_sum(n)==sigma
        trig=arb(1)
        if policy=="wall_sine":
            if pos in WALLS:
                # At odd / 88, sin(44 pi x) is +/-1 and cos(44 pi x) is zero.
                trig=abs((2*arb.pi()*x).cos()) if n==21 else arb(1)
            else:
                trig=abs((2*arb.pi()*n*x).sin())
        parts.append(real(F(sigma,n))*root*(-n*u).exp()*trig)
    return [*parts,tail(q,u,22)]


def check_physical(run):
    case=run["case"]
    ctx.prec=1024
    r=ball(run["final_r"])
    coeffs=list(map(ball,run["final_coefficients"]))
    test_points=[F(3,13),F(4,11)]
    assert not set(test_points).intersection(WALLS)
    results=[]
    for i,pos in enumerate(WALLS+test_points):
        fitted=i<len(WALLS)
        x=real(pos)
        u=2*arb.pi()*((1-x)*(1+x)).sqrt()
        q=(-u).exp()
        parts=analytic_parts(pos,u,q,case)
        remainder=sum(parts)
        if fitted:
            cap=F(run["tail_upper"][i])
            assert 0 < bounds(remainder)[1] <= cap
            if len(parts)==3:
                caps=list(map(F,run["component_uppers"][i]))
                assert len(caps)==3 and all(bounds(v)[1]<=c for v,c in zip(parts,caps))
                assert sum(caps)<=cap
            norm=sum(arb(divisor_sum(n))*q**n/arb(n).sqrt() for n in range(1,len(coeffs)+1))
            interp=(arb.pi()/(2*u)).sqrt()*(1/(2*u)).exp()*norm*(arb(2)**-182)
            assert bounds(interp)[1]<=F(run["interpolation_upper"][i])
        res=arb(0)
        for n,a in enumerate(coeffs,1):
            if fitted:
                kernel=acb(n*u).bessel_k(acb(0,r.mid()))
                assert kernel.is_finite() and kernel.imag.contains(0)
                k=kernel.real
            else:
                k=independent_kernel(n*u,r.mid())
            # Uniform bound for order uncertainty, |dK/dr| <= exp(-nu)/(nu).
            k+=arb(0,(r.rad()*q**n/(n*u)).upper())
            mode=(2*arb.pi()*n*x).sin()*k
            res+=a*mode
            if n==5:
                shift=real("1e-6")*mode
        res+=arb(0,remainder.upper())
        assert res.contains(0) and not (res+shift).contains(0)
        results.append(dict(x=str(pos),tail_upper=str(bounds(remainder)[1]),
                            residual=endpoints(res),shifted=endpoints(res+shift)))
    return dict(wall_rows=results[:22],off_grid_integrals=results[22:])


def check_case(case,runs,public):
    first=runs[0]
    n,policy=CASES[case]
    assert len(first["final_coefficients"])==n and first["final_coefficients"][4]==first["history"][-1]["a5_exact"]
    assert all(contains(list(map(F,c)),p) for c,p in zip(first["final_coefficients"],public[1]))
    assert first["component_order"]==["mode_21","mode_22","from_23"]
    assert len(first["component_uppers"])==(0 if policy=="original" else 22)
    for block,r in enumerate(runs,1):
        assert (r["case"],r["modes"],r["tail_policy"],r["block"],r["slot"])==(case,n,policy,block,ORDERS[block-1].index(case)+1)
        assert (r["nodes"],r["bits"],r["bessel_bits"],r["wall_count"],r["method"])==(52,384,512,22,"gram")
        assert list(map(F,r["wall_x"]))==WALLS and list(map(F,r["coarse_lambda"]))==[F("404.01"),F("407.54")]
        assert len(r["physical_residuals"])==len(r["tail_upper"])==len(r["interpolation_upper"])==22
        assert all(F(lo)<=0<=F(hi) for lo,hi in r["physical_residuals"])
        assert all(r[k]==first[k] for k in ("t_initial","r_origin","final_r","final_coefficients","physical_residuals",
                                            "component_uppers","tail_upper","interpolation_upper"))
        assert [h["iteration"] for h in r["history"]]==list(range(1,9))
        for step,h in enumerate(r["history"]):
            assert h["wall_columns_used"]==22 and 0<=F(h["defect_upper"])<F(1,2)
            for q,ref in zip(QUANTITIES,(public[0],public[1][4])):
                pair=list(map(F,h[q+"_exact"]))
                assert pair[1]-pair[0]==F(h[q+"_width"])>0 and contains(pair,ref)
                assert h[q+"_exact"]==first["history"][step][q+"_exact"]
    last=first["history"][-1]
    times=[r["process_wall_seconds"] for r in runs]
    result=dict(wall_times=times,median_seconds=median(times),range_seconds=[min(times),max(times)],
                median_setup_seconds=median(r["setup_seconds"] for r in runs),
                first_joint_step=next(h["iteration"] for h in first["history"]
                                     if F(h["lambda_width"])<=F("8.701e-17") and F(h["a5_width"])<=F("8.91e-17")),
                final_allowances=last["halfwidth_allowances_approx"],validation=check_physical(first))
    for q in QUANTITIES:
        pair=list(map(F,last[q+"_exact"]))
        display=decimal_interval(pair)
        assert contains(list(map(F,display)),pair)
        result[q]=dict(exact=last[q+"_exact"],width=last[q+"_width"],width_approx=float(pair[1]-pair[0]),
                       outward_50dp=display)
    if policy!="original":
        shares=[F(v[0])/sum(map(F,v)) for v in first["component_uppers"]]
        result["mode21_share_of_tail_budget_range"]=list(map(str,(min(shares),max(shares))))
    return result


def verify(folder):
    env=load(folder/"environment.json")
    assert env["workers"]==1 and env["orders"]==list(ORDERS)
    for k,v in env["source_sha256"].items():
        assert hashlib.sha256((ROOT/k).read_bytes()).hexdigest()==v
    assert len(list(folder.glob("*_r*.json")))==16
    public=public_record()
    primary={}
    cases={}
    for case in CASES:
        runs=[load(folder/f"{case}_r{i}.json") for i in range(1,5)]
        primary[case]=runs[0]
        cases[case]=check_case(case,runs,public)
    for key in ("A","D"):
        r=primary[key]
        old=load(ROOT/"results_state8_fixed_walls"/f"n{r['modes']}_gram_r1.json")
        for field in ("final_r","final_coefficients","tail_upper","interpolation_upper","physical_residuals",
                      "wall_x","t_initial","r_origin"):
            assert r[field]==old[field]
        for h,v in zip(r["history"],old["history"]):
            assert all(h[q+"_exact"]==v[q+"_exact"] for q in QUANTITIES)
    for r in primary.values():
        assert r["t_initial"]==primary["A"]["t_initial"] and r["r_origin"]==primary["A"]["r_origin"]
    for key in ("B","C"):
        assert primary[key]["interpolation_upper"]==primary["A"]["interpolation_upper"]
        assert [v[2] for v in primary[key]["component_uppers"]]==primary["D"]["tail_upper"]
    for i in range(22):
        caps=[F(primary[k]["tail_upper"][i]) for k in "ABCD"]
        assert caps[0]>caps[1]>=caps[2]>caps[3]
        assert primary["B"]["component_uppers"][i][1:]==primary["C"]["component_uppers"][i][1:]
    effects={}
    for q in QUANTITIES:
        widths={k:F(v[q]["width"]) for k,v in cases.items()}
        gains={pair:widths[pair[0]]/widths[pair[1]] for pair in ("AB","AC","BC","BD","CD","AD")}
        assert gains["AC"]*gains["CD"]==gains["AD"]
        nested={}
        for pair in gains:
            a,b=[list(map(F,cases[k][q]["exact"])) for k in pair]
            assert max(a[0],b[0])<=min(a[1],b[1])
            nested[pair]=contains(a,b)
        effects[q]=dict(width_ratios={k:str(v) for k,v in gains.items()},
                        width_ratios_approx={k:float(v) for k,v in gains.items()},
                        log_gap_closed_approx=log(gains["AC"])/log(gains["AD"]),nested=nested)
    effects["median_seconds_difference"]={k:cases[k[1]]["median_seconds"]-cases[k[0]]["median_seconds"]
                                         for k in ("AB","AC","BC","CD","AD")}
    return dict(cases=cases,effects=effects,archived_control_endpoints_reproduced=True,
                unchanged_retained_interpolation_bounds=True,from23_matches_22_mode_control=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    folder=parser.parse_args().folder
    save(folder/"comparison.json",verify(folder))
    print("Verified individual bounds, control replays, all checkpoints and off-grid residuals.")
