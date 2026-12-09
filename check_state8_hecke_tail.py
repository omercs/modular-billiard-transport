"""Replay the adaptive induction and independently check its products, tails and wall equations."""
import argparse
from fractions import Fraction as F
import hashlib
from math import log
from pathlib import Path
from statistics import median

from flint import acb, arb, arb_mat, ctx
from audit_state8_fourier_bounds import independent_kernel
from check_state8_fixed_walls import ball, public_record
from check_state8_fourier_refinement import contains, decimal_interval, load, tail
from check_state8_split_tail import WALLS, check_physical
from run_state8_hecke_tail import ORDERS, ROOT, save
from state8_fixed_walls import FixedWallEquations, endpoints
from state8_fourier_interval import bounds, exact, real

QUANTITIES=("lambda","a5")
FACTORS=(2,3,7,11)


def analytic_terms(pos,caps):
    x=real(pos)
    u=2*arb.pi()*((1+x)*(1-x)).sqrt()
    q=(-u).exp()
    if pos in WALLS:
        # sin(44 pi x) is +/-1 and |sin(42 pi x)|=|cos(2 pi x)|.
        trig=(abs((2*arb.pi()*x).cos()),arb(1))
    else:
        trig=tuple(abs((2*arb.pi()*n*x).sin()) for n in (21,22))
    b=[real(caps[str(n)])*angle*(-n*u).exp()*(arb.pi()/(2*n*u)).sqrt()
       for n,angle in zip((21,22),trig)]
    return [*b,tail(q,u,22)]


def check_chain(run,fixed,square,public):
    ctx.prec,ctx.threads=384,1
    eq=FixedWallEquations(20)
    t=eq.initial
    a=[arb(1)]+[arb(0,v) for v in eq.priors[1:]]
    assert len(WALLS)==len(eq.x)==22 and eq.x==WALLS
    assert run["static_component_uppers"]==fixed["component_uppers"]
    assert run["interpolation_upper"]==fixed["interpolation_upper"]==[str(exact(v)) for v in eq.interp]
    prev={}
    for n,sigma in (("21",32),("22",36)):
        v=F(run["prior_caps"][n])
        assert v*v*int(n)>=sigma**2 and v>0
        prev[n]=[-v,v]
    trace=[]
    parent_tail=list(map(F,fixed["tail_upper"]))
    for h in run["history"]:
        w=h["tail_witness"]
        assert all(w["input_factors"][str(i)]==endpoints(a[i-1]) for i in FACTORS)
        caps={}
        for n,i,j in (("21",3,7),("22",2,11)):
            lo,hi=[list(map(F,w["input_factors"][str(k)])) for k in (i,j)]
            p=[lo[0]*hi[0],lo[0]*hi[1],lo[1]*hi[0],lo[1]*hi[1]]
            raw=[min(p),max(p)]
            signed=[max(prev[n][0],raw[0]),min(prev[n][1],raw[1])]
            assert list(map(F,w["unclipped"][n]))==raw and list(map(F,w["signed"][n]))==signed
            assert contains(signed,public[1][int(n)-1])
            sq=list(map(F,square["final_coefficients"][int(n)-1]))
            assert max(sq[0],signed[0])<=min(sq[1],signed[1])
            caps[n]=max(map(abs,signed))
            assert caps[n]==F(w["caps"][n])
            prev[n]=signed
        assert len(w["component_uppers"])==len(w["tail_upper"])==22
        used=list(map(F,w["tail_upper"]))
        with ctx.workprec(1024):
            for i,x in enumerate(WALLS):
                v=analytic_terms(x,caps)
                terms=list(map(F,w["component_uppers"][i]))
                assert len(terms)==3 and all(bounds(b)[1]<=z for b,z in zip(v,terms))
                assert terms[2]==F(square["tail_upper"][i])
                assert sum(terms)<=used[i]<=parent_tail[i]
        # Re-run the contractor from the actual preceding full box using only
        # independently audited row budgets. This checks the parent-child chain.
        eq.tail=[real(v) for v in used]
        eq.error=arb_mat([[arb(0,v+p)] for v,p in zip(eq.tail,eq.interp)])
        t,a,_=eq.contract(t,a,"gram")
        assert h["lambda_exact"]==endpoints(eq.level(t)) and h["a5_exact"]==endpoints(a[4])
        assert all(h["output_factors"][str(i)]==endpoints(a[i-1]) for i in FACTORS)
        assert all(contains(list(map(F,endpoints(c))),ref) for c,ref in zip(a,public[1]))
        parent_tail=used
        trace.append(dict(step=h["iteration"],caps=w["caps"],signed=w["signed"]))
    assert run["final_coefficients"]==[endpoints(v) for v in a]
    assert run["final_r"]==endpoints(eq.origin+eq.scale*t)
    assert run["tail_upper"]==run["history"][-1]["tail_witness"]["tail_upper"]
    assert run["component_uppers"]==run["history"][-1]["tail_witness"]["component_uppers"]
    initial=run["history"][0]
    assert initial["tail_witness"]["tail_upper"]==fixed["tail_upper"]
    assert all(initial[q+"_exact"]==fixed["history"][0][q+"_exact"] for q in QUANTITIES)
    return trace


def adaptive_holdouts(run):
    ctx.prec=1024
    caps=run["history"][-1]["tail_witness"]["caps"]
    r=ball(run["final_r"])
    a=list(map(ball,run["final_coefficients"]))
    result=[]
    for i,pos in enumerate(WALLS+[F(3,13),F(4,11)]):
        x=real(pos)
        u=2*arb.pi()*((1+x)*(1-x)).sqrt()
        q=(-u).exp()
        wall=arb(0)
        for n,coeff in enumerate(a,1):
            if i>=len(WALLS):
                k=independent_kernel(n*u,r.mid())
            else:
                b=acb(n*u).bessel_k(acb(0,r.mid()))
                assert b.is_finite() and b.imag.contains(0)
                k=b.real
            k+=arb(0,(r.rad()*q**n/(n*u)).upper())
            kernel=(2*arb.pi()*n*x).sin()*k
            wall+=coeff*kernel
            if n==5:
                shift=real("1e-6")*kernel
        wall+=arb(0,sum(analytic_terms(pos,caps)).upper())
        assert wall.contains(0) and not (wall+shift).contains(0)
        result.append(dict(x=str(pos),residual=endpoints(wall),shifted=endpoints(wall+shift)))
    return dict(wall_rows=result[:22],off_grid_integrals=result[22:])


def verify(folder):
    env=load(folder/"environment.json")
    assert env["orders"]==list(ORDERS) and env["workers"]==1
    for k,v in env["source_sha256"].items():
        assert hashlib.sha256((ROOT/k).read_bytes()).hexdigest()==v
    assert len(list(folder.glob("*_r*.json")))==18
    public=public_record()
    primary={}
    rows={}
    for label,modes in (("F",20),("A",20),("S",22)):
        runs=[load(folder/f"{label}_r{i}.json") for i in range(1,7)]
        first=runs[0]
        primary[label]=first
        assert len(first["final_coefficients"])==modes and len(first["physical_residuals"])==22
        assert all(F(lo)<=0<=F(hi) for lo,hi in first["physical_residuals"])
        assert all(contains(list(map(F,c)),v) for c,v in zip(first["final_coefficients"],public[1]))
        for i,r in enumerate(runs,1):
            assert (r["block"],r["slot"],r["treatment"])==(i,ORDERS[i-1].index(label)+1,label)
            assert (r["modes"],r["wall_count"],r["nodes"],r["bits"],r["bessel_bits"],r["method"])==(modes,22,52,384,512,"gram")
            assert list(map(F,r["wall_x"]))==WALLS and list(map(F,r["coarse_lambda"]))==[F("404.01"),F("407.54")]
            assert [h["iteration"] for h in r["history"]]==list(range(1,9))
            for k in ("final_coefficients","final_r","physical_residuals","component_uppers","tail_upper","interpolation_upper","r_origin","t_initial"):
                assert r[k]==first[k]
            for h,base in zip(r["history"],first["history"]):
                assert h["wall_columns_used"]==22 and 0<=F(h["defect_upper"])<F(1,2)
                for q,ref in zip(QUANTITIES,(public[0],public[1][4])):
                    pair=list(map(F,h[q+"_exact"]))
                    assert contains(pair,ref) and pair[1]-pair[0]==F(h[q+"_width"])>0
                    assert h[q+"_exact"]==base[q+"_exact"]
                if label=="A":
                    assert h["tail_witness"]==base["tail_witness"] and h["output_factors"]==base["output_factors"]
        if label!="A":
            archive=load(ROOT/"results_state8_split_tail"/({"F":"C_r1.json","S":"D_r1.json"}[label]))
            for k in ("component_uppers","tail_upper","interpolation_upper","final_coefficients","final_r","physical_residuals"):
                assert archive[k]==first[k]
            for prev,now in zip(archive["history"],first["history"]):
                assert all(now[q+"_exact"]==prev[q+"_exact"] for q in QUANTITIES)
        times=[r["process_wall_seconds"] for r in runs]
        last=first["history"][-1]
        row=dict(times=times,median_seconds=median(times),range_seconds=[min(times),max(times)],
                 median_setup_seconds=median(r["setup_seconds"] for r in runs),
                 final_allowances=last["halfwidth_allowances_approx"])
        for q in QUANTITIES:
            interval=list(map(F,last[q+"_exact"]))
            display=decimal_interval(interval)
            assert contains(list(map(F,display)),interval)
            row[q]=dict(exact=last[q+"_exact"],width=last[q+"_width"],width_approx=float(F(last[q+"_width"])),outward_50dp=display)
        rows[label]=row
    assert all(r["r_origin"]==primary["F"]["r_origin"] and r["t_initial"]==primary["F"]["t_initial"] for r in primary.values())
    trace=check_chain(primary["A"],primary["F"],primary["S"],public)
    for label in rows:
        rows[label]["validation"]=adaptive_holdouts(primary[label]) if label=="A" else check_physical(primary[label])
    effects={}
    for q in QUANTITIES:
        gains={}
        nested={}
        for pair in ("FA","AS","FS"):
            left,right=(rows[k][q] for k in pair)
            gains[pair]=F(left["width"])/F(right["width"])
            a,b=map(lambda s:list(map(F,s["exact"])),(left,right))
            assert max(a[0],b[0])<=min(a[1],b[1])
            nested[pair]=contains(a,b)
        assert gains["FA"]*gains["AS"]==gains["FS"]
        effects[q]=dict(width_ratios={k:str(v) for k,v in gains.items()},approx={k:float(v) for k,v in gains.items()},
                        fraction_log_gap_closed=log(gains["FA"])/log(gains["FS"]),nested=nested)
    signed_checks={}
    for n,pair in trace[-1]["signed"].items():
        interval=list(map(F,pair))
        square=list(map(F,primary["S"]["final_coefficients"][int(n)-1]))
        signed_checks[n]=dict(signed_outward_50dp=decimal_interval(interval),signed_width=str(interval[1]-interval[0]),
                              square_width=str(square[1]-square[0]),square_contains_signed=contains(square,interval))
    last_components=[list(map(F,terms)) for terms in primary["A"]["component_uppers"]]
    shares=[v[0]/sum(v) for v in last_components]
    return dict(cases=rows,effects=effects,product_trace=trace,final_product_checks=signed_checks,
                last_mode21_budget_share_range=list(map(str,(min(shares),max(shares)))),
                verified_adaptive_wall_updates=8*22,first_step_identical_to_fixed=True,
                both_controls_reproduced=True,full_parent_box_replay=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    folder=parser.parse_args().folder
    save(folder/"comparison.json",verify(folder))
    print("Verified parent boxes, both Hecke products, all 176 wall updates, controls and holdouts.")
