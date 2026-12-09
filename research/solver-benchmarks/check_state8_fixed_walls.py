"""Independent post-fit checks of the state-eight fixed-wall comparison."""
import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
from statistics import median

from flint import acb, arb, arb_mat, ctx
from audit_state8_fourier_bounds import divisor_sum, independent_kernel
from check_state8_fourier_refinement import contains, decimal_interval, load, tail
from reference_comparison.check_state8 import DIGEST, REFERENCE
from run_state8_fixed_walls import ROOT, check_direct, save
from state8_fixed_walls import endpoints, left_transform
from state8_fourier_interval import real

QUANTITIES = ("lambda","a5")


def ball(pair):
    lo,hi = map(real,pair)
    return lo.union(hi)


def rational_fixture():
    ctx.prec = 384
    # Rows (x,y/1024); the unscaled Gram matrix is [[6,-1],[-1,3]].
    xy = [(1,0),(0,1),(1,1),(2,-1)]
    jac = arb_mat([[arb(x),arb(y)/1024] for x,y in xy])
    p = left_transform(jac,"gram")
    for i,(x,y) in enumerate(xy):
        for j,expected in enumerate((F(3*x+y,17),F(1024*(x+6*y),17))):
            assert abs(p[j,i]-real(expected)) < arb(2)**-320
    # The last redundant row still carries its own error into each transformed row.
    residual = arb_mat([[0],[0],[0],[arb(0,1)]])
    transported = p*residual
    for j in range(2):
        assert not p[j,3].contains(0)
        assert transported[j,0].contains(p[j,3]) and transported[j,0].contains(-p[j,3])


def public_record():
    data=REFERENCE.read_bytes()
    assert hashlib.sha256(data).hexdigest()==DIGEST
    form=json.loads(b"\n".join(v for v in data.splitlines() if v.strip() and not v.startswith(b"#")))
    assert (form["maass_label"],form["symmetry"],form["weight"],form["level"])==("1.0.1.11.1",1,0,1)
    a=[(F(c)-F(e),F(c)+F(e)) for c,e in zip(form["coefficients"],form["coefficient_errors"])]
    r,e=F(form["spectral_parameter"]),F(form["spectral_error"])
    return [(r-e)**2+F(1,4),(r+e)**2+F(1,4)],a


def direct_wall(xpos,r,coeffs,use_integral):
    x=real(xpos)
    u=2*arb.pi()*((1-x)*(1+x)).sqrt()
    q=(-u).exp()
    wall=arb(0)
    for n,a in enumerate(coeffs,1):
        if use_integral:
            k=independent_kernel(n*u,r.mid())
        else:
            b=acb(n*u).bessel_k(acb(0,r.mid()))
            assert b.is_finite() and b.imag.contains(0)
            k=b.real
        k+=arb(0,(r.rad()*q**n/(n*u)).upper())
        kernel=(2*arb.pi()*n*x).sin()*k
        wall+=a*kernel
        if n==5:
            shift=real("1e-6")*kernel
    wall+=arb(0,tail(q,u,len(coeffs)).upper())
    assert wall.contains(0) and not (wall+shift).contains(0)
    return dict(x=str(xpos),residual=endpoints(wall),shifted_residual=endpoints(wall+shift))


def check_walls(run,walls):
    ctx.prec=1024
    n=run["modes"]
    assert len(run["physical_residuals"])==len(run["tail_upper"])==len(run["interpolation_upper"])==22
    assert all(F(lo)<=0<=F(hi) for lo,hi in run["physical_residuals"])
    coeffs=list(map(ball,run["final_coefficients"]))
    r=ball(run["final_r"])
    raw=[]
    for i,pos in enumerate(walls):
        x=real(pos)
        u=2*arb.pi()*((1-x)*(1+x)).sqrt()
        q=(-u).exp()
        prior_sum=sum(arb(divisor_sum(m))*q**m/arb(m).sqrt() for m in range(1,n+1))
        interp=(arb.pi()/(2*u)).sqrt()*(1/(2*u)).exp()*prior_sum*arb(2)**-182
        assert tail(q,u,n).upper()<=real(run["tail_upper"][i])
        assert interp.upper()<=real(run["interpolation_upper"][i])
        raw.append(direct_wall(pos,r,coeffs,False))
    held=[F(3,13),F(4,11)]
    assert not set(walls).intersection(held)
    return dict(direct_bessel_rows=raw,off_grid_integral=[direct_wall(x,r,coeffs,True) for x in held])


def check_method(runs,ref,public,walls):
    first=runs[0]
    n=first["modes"]
    assert len(first["final_coefficients"])==n and first["final_coefficients"][4]==first["history"][-1]["a5_exact"]
    assert all(contains(list(map(F,c)),p) for c,p in zip(first["final_coefficients"],public[1]))
    for r in runs:
        assert (r["bits"],r["bessel_bits"],r["nodes"],r["wall_count"],r["modes"],r["method"])==(384,512,52,22,n,"gram")
        assert list(map(F,r["wall_x"]))==walls and r["coarse_lambda"]==ref["coarse_lambda"]
        assert r["r_origin"]==ref["r_origin"] and r["t_initial"]==ref["starting_t"]
        assert all(r[k]==first[k] for k in ("final_coefficients","final_r","tail_upper","interpolation_upper","physical_residuals"))
        assert [h["iteration"] for h in r["history"]]==list(range(1,9))
        for h,repeat in zip(r["history"],first["history"]):
            assert h["wall_columns_used"]==22 and 0<=F(h["defect_upper"])<F(1,2)
            for q,external in zip(QUANTITIES,(public[0],public[1][4])):
                a=list(map(F,h[q+"_exact"]))
                assert contains(a,external) and a[1]-a[0]==F(h[q+"_width"])>0
                assert h[q+"_exact"]==repeat[q+"_exact"]
    times=[r["process_wall_seconds"] for r in runs]
    last=first["history"][-1]
    result=dict(wall_times=times,median_seconds=median(times),range_seconds=[min(times),max(times)],
                median_setup_seconds=median(r["setup_seconds"] for r in runs),
                all_published_coefficient_balls_enclosed=n,rows_per_contraction=22,
                max_midpoint_defect=max(float(F(h["defect_upper"])) for h in first["history"]),
                final_allowances=last["halfwidth_allowances_approx"],wall_checks=check_walls(first,walls))
    for q in QUANTITIES:
        a=list(map(F,last[q+"_exact"]))
        displayed=decimal_interval(a)
        assert contains(list(map(F,displayed)),a)
        result[q]=dict(exact=last[q+"_exact"],width=last[q+"_width"],width_approx=float(a[1]-a[0]),
                       outward_50dp=displayed)
    return result


def compare(folder):
    env=load(folder/"environment.json")
    for name,h in env["source_sha256"].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h
    assert env["workers"]==1 and env["blocks"]==[[22,20],[20,22],[20,22],[22,20]]
    ref=load(folder/"frozen_square.json")
    direct=load(folder/"generalized_square_direct.json")
    archive=ROOT/"results_state8_crossed_grid"
    check_direct(load(archive/"D_n22_m52_r1.json"),ref)
    check_direct(ref,direct)
    rational_fixture()
    public=public_record()
    walls=[F(2*j+1,88) for j in range(22)]
    cases={}
    for n in (20,22):
        runs=[load(folder/f"n{n}_gram_r{i}.json") for i in range(1,5)]
        assert runs[0]["modes"]==n
        cases[n]=check_method(runs,ref,public,walls)
    square=load(folder/"n22_gram_r1.json")
    assert square["tail_upper"]==ref["tail_upper"] and square["interpolation_upper"]==ref["interpolation_upper"]
    regression={}
    effects={}
    old20=load(archive/"B_n20_m52_r1.json")["history"][-1]
    for q in QUANTITIES:
        matches=[]
        for a,b in zip(square["history"],ref["history"]):
            p,v=list(map(F,a[q+"_exact"])),list(map(F,b[q+"_exact"]))
            assert max(p[0],v[0])<=min(p[1],v[1])
            matches.append(p==v)
        regression[q]=dict(checkpoint_endpoint_match=matches,final_width_matches=
                           square["history"][-1][q+"_width"]==ref["history"][-1][q+"_width"])
        a,b=cases[20][q],cases[22][q]
        ratio=F(a["width"])/F(b["width"])
        inside=contains(list(map(F,a["exact"])),list(map(F,b["exact"])))
        assert max(F(a["exact"][0]),F(b["exact"][0]))<=min(F(a["exact"][1]),F(b["exact"][1]))
        effects[q]=dict(width_ratio=str(ratio),width_ratio_approx=float(ratio),square_inside_rectangular=inside,
                        rectangular_over_old_20_wall_width=str(F(a["width"])/F(old20[q+"_width"])))
    return dict(cases=cases,effects=effects,median_time_ratio=cases[22]["median_seconds"]/cases[20]["median_seconds"],
                median_seconds_added=cases[22]["median_seconds"]-cases[20]["median_seconds"],
                frozen_direct_exact_match_all_steps=True,gram_square_regression=regression,
                rectangular_rational_fixture_passed=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    folder=parser.parse_args().folder
    save(folder/"comparison.json",compare(folder))
    print("Verified the square regression, fixed-wall certificates, independent budgets and holdouts.")
