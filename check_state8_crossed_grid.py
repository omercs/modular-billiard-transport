"""Validate the crossed-grid certificates and compute the fixed-factor comparisons."""
import argparse
from fractions import Fraction
import hashlib
from pathlib import Path
from statistics import median

from check_state8_fourier_refinement import (
    QUANTITIES, check_budgets, contains, decimal_interval, holdouts, load, published_record
)
from run_state8_crossed_grid import CASES, ORDERS, ROOT, save


def check_case(folder, case, public):
    modes,nodes = CASES[case]
    runs = [load(folder/f"{case}_n{modes}_m{nodes}_r{i}.json") for i in range(1,5)]
    first = runs[0]
    check_budgets(first)
    for block,run in enumerate(runs,1):
        assert (run["modes"],run["nodes"],run["bits"],run["bessel_bits"],run["budget"]) == (
            modes,nodes,384,512,"tight")
        assert (run["block"],run["position"],run["case"]) == (block, ORDERS[block-1].index(case)+1,case)
        assert run["coarse_lambda"] == ["40401/100","20377/50"]
        assert len(run["history"]) == 8
        assert all(run[k]==first[k] for k in ("starting_t","r_origin","tail_upper","interpolation_upper"))
        for i,h in enumerate(run["history"],1):
            assert h["iteration"]==i
            for q in QUANTITIES:
                pair = list(map(Fraction,h[q+"_exact"]))
                assert contains(pair,public[q]) and pair[1]-pair[0] == Fraction(h[q+"_width"]) > 0
                assert h[q+"_exact"] == first["history"][i-1][q+"_exact"]
        stops = [h["iteration"] for h in run["history"] if Fraction(h["lambda_width"]) <= Fraction("8.701e-17")
                 and Fraction(h["a5_width"]) <= Fraction("8.91e-17")]
        assert min(stops) == run["first_joint_iteration"]
    last = first["history"][-1]
    times = [r["process_wall_seconds"] for r in runs]
    summary = dict(modes=modes,nodes=nodes,initial_t=first["starting_t"],r_origin=first["r_origin"],
                   process_times=times,median_seconds=median(times),range_seconds=[min(times),max(times)],
                   median_setup_seconds=median(r["setup_seconds"] for r in runs),
                   first_joint_iteration=first["first_joint_iteration"],
                   last_halfwidth_allowances_approx=last["halfwidth_allowances_approx"],
                   holdout_checks=holdouts(first))
    for q in QUANTITIES:
        pair = list(map(Fraction,last[q+"_exact"]))
        shown = decimal_interval(pair)
        assert contains(list(map(Fraction,shown)),pair)
        summary[q] = dict(exact=last[q+"_exact"],outward_50dp=shown,full_width=last[q+"_width"],
                          full_width_approx=float(Fraction(last[q+"_width"])),
                          checkpoints_containing_public_ball=8*len(runs))
    return summary


def compare_pair(left,right):
    out = dict(median_time_ratio=right["median_seconds"]/left["median_seconds"],
               median_extra_seconds=right["median_seconds"]-left["median_seconds"])
    for q in QUANTITIES:
        ratio = Fraction(left[q]["full_width"])/Fraction(right[q]["full_width"])
        out[q] = dict(width_ratio=str(ratio),width_ratio_approx=float(ratio),
                      width_reduction_percent=100*float(1-1/ratio),
                      new_inside_old=contains(list(map(Fraction,left[q]["exact"])),
                                              list(map(Fraction,right[q]["exact"]))))
    return out


def verify(folder):
    env = load(folder/"environment.json")
    for name,expected in env["source_sha256"].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected
    assert env["orders"]==list(ORDERS) and env["workers"]==1
    assert len(list(folder.glob("*_r*.json")))==16
    record = published_record()
    public = {q:list(map(Fraction,record[key]["published_interval_exact"]))
              for q,key in zip(QUANTITIES,("lambda_8","a_5"))}
    cases = {case:check_case(folder,case,public) for case in CASES}
    for row in cases.values():
        assert row["initial_t"] == cases["A"]["initial_t"] and row["r_origin"] == cases["A"]["r_origin"]
    for q in QUANTITIES:
        intervals = [list(map(Fraction,row[q]["exact"])) for row in cases.values()]
        assert max(v[0] for v in intervals) <= min(v[1] for v in intervals)
    comparisons = {left+right:compare_pair(cases[left],cases[right])
                   for left,right in ("AB","CD","AC","BD","AD")}
    row_changes = {}
    for left,right in ("AB","CD"):
        before,after = [load(folder/f"{s}_n{CASES[s][0]}_m{CASES[s][1]}_r1.json")
                        for s in (left,right)]
        assert before["tail_upper"] == after["tail_upper"]
        ratios = [Fraction(x)/Fraction(y) for x,y in
                  zip(before["interpolation_upper"],after["interpolation_upper"])]
        assert len(ratios)==before["modes"] and all(r==16384 for r in ratios)
        row_changes[left+right]=dict(rows_checked=len(ratios),identical_tail_bounds=True,
                                     interpolation_bound_ratio=16384)
    interactions = {}
    for q in QUANTITIES:
        def gain(change):
            return Fraction(comparisons[change][q]["width_ratio"])
        interaction = gain("CD")/gain("AB")
        assert interaction == gain("BD")/gain("AC")
        assert gain("AD") == gain("AB")*gain("BD") == gain("AC")*gain("CD")
        interactions[q] = dict(ratio=str(interaction),approx=float(interaction))
    archive = load(ROOT/"results_state8_fourier_refinement/comparison.json")
    prior = {}
    for letter,label in (("A","n20_384_tight"),("D","n22_416_tight")):
        comparison = {}
        for q in QUANTITIES:
            new = cases[letter][q]
            old = archive[label][q]
            ratio = Fraction(new["full_width"])/Fraction(old["last_width"])
            both = [list(map(Fraction,v)) for v in (new["exact"],old["final_exact"])]
            assert max(a[0] for a in both) <= min(a[1] for a in both)
            match = new["exact"]==old["final_exact"]
            if letter=="A":
                assert match
            comparison[q] = dict(same_endpoints=match,new_over_archived_width=str(ratio),
                                 archived_enclosed=contains(*both))
        prior[label] = comparison
    return dict(cases=cases,comparisons=comparisons,interactions=interactions,
                row_budget_checks=row_changes,historical_checks=prior)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    folder = parser.parse_args().folder
    save(folder/"comparison.json",verify(folder))
    print("Verified four grid certificates, all repeats, budget checks, holdouts and exact width ratios.")
