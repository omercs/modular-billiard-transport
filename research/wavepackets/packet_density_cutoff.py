"""Compare every sampled sign of the 20- and 40-mode charge profiles."""
import argparse
from fractions import Fraction as F

import initial_packet_weights as base
from check_height_current import intersection
from height_current_spectrum import DIR, write_or_check
from packet_scattering import DEST, PACKETS, TIMES, UPPER_DIR
from packet_scattering_density import HEIGHTS, profiles, strip_check


def sign(box):
    lo,hi = map(F,box)
    return "negative" if hi < 0 else "positive" if lo > 0 else "unresolved"


def compare(twenty, forty):
    primary, checks = {}, {}
    for control in (False,True):
        local = {}
        primary[control] = profiles(control,40,local)
        checks[control] = local
    counts, records, zero_errors = {}, {}, {}
    for name in PACKETS:
        counts[name] = {}
        records[name] = []
        zero_errors[name] = {}
        forty[name] = []
        for i,h in enumerate(HEIGHTS):
            row = []
            for j,t in enumerate(TIMES):
                a = twenty[name][i][j]
                b = intersection(primary[False][name][i][j],primary[True][name][i][j])
                row.append(b)
                s20,s40 = sign(a),sign(b)
                label = "later" if t else ("initial_exact_zero" if h == 1 or h >= 2 else "initial_inside")
                tally = counts[name].setdefault(label,dict(samples=0,negative20=0,negative40=0,
                                           both_negative=0,unresolved20=0,unresolved40=0))
                tally["samples"] += 1
                tally["negative20"] += s20 == "negative"
                tally["negative40"] += s40 == "negative"
                tally["both_negative"] += s20 == s40 == "negative"
                tally["unresolved20"] += s20 == "unresolved"
                tally["unresolved40"] += s40 == "unresolved"
                if label == "initial_exact_zero":
                    for key,bounds in (("20",a),("40",b)):
                        size = max(abs(F(v)) for v in bounds)
                        peak = zero_errors[name].get(key)
                        if peak is None or size > F(peak["absolute_upper_bound"]):
                            zero_errors[name][key] = dict(y=str(h),absolute_upper_bound=base.display((0,size))[1])
                if "positive" != s20 or "positive" != s40:
                    full = None
                    if label == "initial_exact_zero":
                        full = ["0","0"]
                    elif s40 != "positive":
                        k = (name,str(h),str(t))
                        full = intersection(checks[False][k],checks[True][k])
                    records[name].append(dict(y=str(h),time=str(t),region=label,
                                 twenty=a,forty=b,full=full))
            forty[name].append(row)
    return dict(counts=counts,candidates=records,initial_exact_zero_max_abs=zero_errors)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args = p.parse_args()
    old = base.load(DEST/"height_profiles.json")
    assert old["heights"] == list(map(str,HEIGHTS)) and old["times"] == list(map(str,TIMES))
    forty = {}
    comparison = compare(old["density_per_log_y"],forty)
    result = dict(heights=old["heights"],times=old["times"],eigenmodes=40,
                  primary=dict(bits=352,harmonics=24),control=dict(bits=416,harmonics=22),
                  density_per_log_y=forty,strip_simpson_max_abs_discrepancy=strip_check(forty,40))
    inputs = [DEST/"height_profiles.json", UPPER_DIR/"strip.json", DIR/"current_higher.json",
              DIR/"current_higher_control.json",*sorted(UPPER_DIR.glob("traces*.json"))]
    from height_current_spectrum import LOW, HIGH
    from phase_published_modes import RECORDS
    comparison["source_hashes"] = {str((base.ROOT/f).relative_to(base.ROOT)):base.digest(f)
                                   for f in [*inputs, LOW, RECORDS, HIGH, "initial_packet_protocol.txt"]}
    write_or_check(DEST/"height_profiles_40.json",result,args.check)
    write_or_check(DEST/"density_sign_audit.json",comparison,args.check)
    print("Verified both 40-mode grids at all 12,675 packet/height/time samples.")
    for name,regions in comparison["counts"].items():
        print(name, regions["later"])
