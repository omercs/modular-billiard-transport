"""Post-fit verification and timing comparison for the fixed-grid state-eight study."""
import argparse
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
from statistics import median

from flint import arb, ctx
from audit_state8_fourier_bounds import divisor_sum, independent_kernel
from reference_comparison.check_state8 import compare as published_record
from state8_fourier_interval import ArcEquations, bounds, real
from state8_fourier_refinement import tighten

ROOT = Path(__file__).resolve().parent
QUANTITIES = ("lambda","a5")


def load(path):
    return json.loads(path.read_text())


def contains(outer,inner):
    return outer[0] <= inner[0] <= inner[1] <= outer[1]


def decimal_interval(pair):
    with localcontext() as context:
        context.prec = 120
        return [str((Decimal(x.numerator)/Decimal(x.denominator)).quantize(
                    Decimal("1e-50"),rounding=direction))
                for x,direction in zip(pair,(ROUND_FLOOR,ROUND_CEILING))]


def tail(q,u,modes):
    k = modes+1
    numerator = k**2 + (1+2*k-2*k**2)*q + (k-1)**2*q*q
    return q**k * numerator/(1-q)**3 * (arb.pi()/(2*k*u)).sqrt()


def check_budgets(run):
    ctx.prec = 1024
    modes, nodes = run["modes"], run["nodes"]
    assert len(run["tail_upper"]) == len(run["interpolation_upper"]) == modes
    for j in range(modes):
        x = real(F(2*j+1,4*modes))
        u = 2*arb.pi()*((1+x)*(1-x)).sqrt()
        q = (-u).exp()
        norm = sum(arb(divisor_sum(n))*q**n / arb(n).sqrt() for n in range(1,modes+1))
        if run["budget"] == "tight":
            truncation = tail(q,u,modes)
            interpolation = (arb.pi()/(2*u)).sqrt()*(1/(2*u)).exp()*norm*arb(2)**(-(7*nodes//2))
        else:
            truncation = (modes+1)**2*q**(modes+1)/(1-4*q)
            interpolation = 2*norm*arb(2)**(-3*nodes)
        for value, key in [(truncation,"tail_upper"),(interpolation,"interpolation_upper")]:
            assert value > 0 and value.upper() <= real(run[key][j])


def holdouts(run):
    modes,nodes,bits = run["modes"],run["nodes"],run["bits"]
    ctx.prec = bits
    ctx.threads = 1
    eq = ArcEquations(modes,nodes,bits)
    tighten(eq,nodes)
    t = eq.initial
    a = [arb(1)] + [arb(0,p) for p in eq.priors[1:]]
    for checkpoint in run["history"]:
        t,a = eq.contract(t,a)
        assert list(map(str,bounds(eq.level(t)))) == checkpoint["lambda_exact"]
        assert list(map(str,bounds(a[4]))) == checkpoint["a5_exact"]
    r = eq.origin+eq.scale*t
    ctx.prec = 1024
    probes = []
    for j,position in [(modes//2,"7/19"),(modes-1,"1")]:
        x = real(F(2*j+1,4*modes))
        u = 2*arb.pi()*((1+x)*(1-x)).sqrt()*modes
        at = real(position)
        truth = (2*arb.pi()*modes*x).sin()*independent_kernel(u,eq.origin+eq.scale*at)
        estimate = arb(0)
        for matrix in reversed(eq.coefficients):
            estimate = estimate*at + matrix[j,modes-1]
        budget = (arb.pi()/(2*u)).sqrt() * (1/(2*u)-u).exp() * arb(2)**(-(7*nodes//2))
        enclosed = estimate+arb(0,budget.upper())
        assert enclosed.contains(truth)
        probes.append(dict(row=j+1,t=position,mode=modes,independent_kernel_enclosed=True,
                           abs_difference_upper=str(bounds(abs(estimate-truth))[1]),
                           allowance_upper=str(bounds(budget)[1])))
    walls = []
    for position in ("3/13","4/11"):
        x = real(position)
        u = 2*arb.pi()*((1+x)*(1-x)).sqrt()
        q = (-u).exp()
        residual = arb(0)
        for n,coeff in enumerate(a,1):
            un = n*u
            # Uniform real-parameter derivative bound from the Bessel integral.
            k = independent_kernel(un,r.mid()) + arb(0,(r.rad()*q**n/un).upper())
            kernel = (2*arb.pi()*n*x).sin()*k
            residual += coeff*kernel
            if n == 5:
                control = real("1e-6")*kernel
        residual += arb(0,tail(q,u,modes).upper())
        assert residual.contains(0) and not (residual+control).contains(0)
        walls.append(dict(x=position,residual=list(map(str,bounds(residual))),
                          shifted_residual=list(map(str,bounds(residual+control)))))
    return dict(kernel_probes=probes,unused_wall_points=walls)


def verify(folder):
    env=load(folder/"environment.json")
    for name,expected in env["source_sha256"].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected
    record=published_record()
    public={q:list(map(F,record[key]["published_interval_exact"]))
            for q,key in zip(QUANTITIES,("lambda_8","a_5"))}
    results={}
    final_pairs={q:[] for q in QUANTITIES}
    for modes,base,nodes,count,old_label in [(20,384,48,3,"primary"),(22,416,52,1,"confirmation")]:
        original=load(ROOT/"results_state8_head_to_head"/f"fourier_{old_label}.json")
        for bits in (base,base+256):
            for budget in ("original","tight"):
                key=f"n{modes}_{bits}_{budget}"
                runs=[load(folder/f"{key}_r{i}.json") for i in range(1,count+1)]
                sample=runs[0]
                check_budgets(sample)
                history=sample["history"]
                assert len(history)==8 and [c["iteration"] for c in history]==list(range(1,9))
                stop=sample["first_joint_iteration"]
                for run in runs:
                    assert (run["nodes"],run["modes"],run["bits"],run["budget"])==(nodes,modes,bits,budget)
                    assert run["first_joint_iteration"]==stop and len(run["history"])==8
                    assert all(run[k]==sample[k] for k in ("tail_upper","interpolation_upper","r_origin","starting_t"))
                    for old,new in zip(history,run["history"]):
                        for q in QUANTITIES:
                            pair=list(map(F,new[q+"_exact"]))
                            assert new[q+"_exact"]==old[q+"_exact"] and contains(pair,public[q])
                            assert pair[1]-pair[0]==F(new[q+"_width"])>0
                    meets=[c["iteration"] for c in run["history"] if F(c["lambda_width"])<=F("8.701e-17") and F(c["a5_width"])<=F("8.91e-17")]
                    assert min(meets)==stop
                if bits==base and budget=="original":
                    assert all(history[stop-1][q+"_exact"]==original[q+"_exact"] for q in QUANTITIES)
                row=dict(first_checkpoint=stop,
                         first_times=[r["first_joint_seconds"] for r in runs],
                         process_times=[r["process_wall_seconds"] for r in runs],
                         median_setup_seconds=median(r["setup_seconds"] for r in runs))
                row["median_first_seconds"]=median(row["first_times"])
                row["median_process_seconds"]=median(row["process_times"])
                row["all_iterations_contain_public_balls"]=True
                for q in QUANTITIES:
                    w=F(history[-1][q+"_width"])
                    pair=list(map(F,history[-1][q+"_exact"]))
                    shown=decimal_interval(pair)
                    assert contains(list(map(F,shown)),pair)
                    assert contains(list(map(F,original[q+"_exact"])),pair)
                    final_pairs[q].append(pair)
                    row[q]=dict(first_width=history[stop-1][q+"_width"],last_width=str(w),
                                widths_approx=[float(F(v[q+"_width"])) for v in history],
                                final_exact=list(map(str,pair)),outward_50dp=shown,
                                gain_over_archived_stop=float(F(original[q+"_width"])/w))
                if bits==base+256 and budget=="tight":
                    row["holdouts"]=holdouts(sample)
                row["last_halfwidth_allowances_approx"]=history[-1]["halfwidth_allowances_approx"]
                results[key]=row
    for pairs in final_pairs.values():
        assert max(p[0] for p in pairs)<=min(p[1] for p in pairs)
    return results


def compare_effects(results):
    effects = {}
    for modes,base in ((20,384),(22,416)):
        original = results[f"n{modes}_{base}_original"]
        low = results[f"n{modes}_{base}_tight"]
        high = results[f"n{modes}_{base+256}_tight"]
        changes = {"time_ratio_for_extra_bits_with_tight_bounds":
                   high["median_process_seconds"]/low["median_process_seconds"]}
        for q in QUANTITIES:
            orig,base_tight,high_tight = [F(row[q]["last_width"]) for row in (original,low,high)]
            changes[q] = dict(
                old_over_new_width_first_stop=str(F(original[q]["first_width"])/F(high[q]["first_width"])),
                old_over_new_width_eighth_iteration=str(orig/high_tight),
                old_stop_over_new_eighth_width=str(F(original[q]["first_width"])/high_tight),
                tight_width_ratio_for_extra_bits=str(base_tight/high_tight),
                low_and_high_precision_endpoints_identical=low[q]["final_exact"]==high[q]["final_exact"])
        effects[f"modes_{modes}"]=changes
    for q in QUANTITIES:
        primary=list(map(F,results["n20_640_tight"][q]["final_exact"]))
        confirmation=list(map(F,results["n22_672_tight"][q]["final_exact"]))
        assert contains(primary,confirmation)
        effects[q+"_primary_over_confirmation_width"]=str((primary[1]-primary[0])/(confirmation[1]-confirmation[0]))
    return effects


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    folder=parser.parse_args().folder
    results=verify(folder)
    (folder/"comparison.json").write_text(json.dumps(results,indent=2)+"\n")
    (folder/"effects.json").write_text(json.dumps(compare_effects(results),indent=2)+"\n")
    print("Verified exact endpoints, row budgets, cross-grid overlap, public balls and off-grid holdouts.")
