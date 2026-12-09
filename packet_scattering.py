"""Propagate three preparations and enclose their conserved Hecke means."""
import argparse
from fractions import Fraction as F

import initial_packet_weights as base
from flint import acb, arb, ctx
from check_height_current import intersection, subtract
from height_current import (Detector, dot, initial_cap_mass, initial_region_charge,
                            region_charge, root_upper, symmetric)
from height_current_spectrum import DIR, EXT, HIGH, LOW, interval, out, write_or_check
from phase_published_modes import RECORDS, around, real
from two_detector_balance import load_lines
from two_detector_strip import DEST as UPPER_DIR

DEST = base.ROOT / "results_packet_scattering"
TIMES = [F(j, 32) for j in range(65)]
PACKETS = {"original": "plain", "toward": "phase", "away": "phase"}


def published():
    rows = [row for name in (LOW, RECORDS, HIGH) for row in base.load(name)["rows"]
            if row["symmetry"] == 1]
    assert len(rows) >= 41 and len({row["maass_label"] for row in rows}) == len(rows)
    return rows


def fourier(row, count):
    values = row["coeffs"].strip("{}").split(",")
    errors = row["errs"].strip("{}").split(",")
    assert len(values) >= count and len(errors) >= count
    coeffs = [around(values[j], errors[j]) for j in range(count)]
    assert coeffs[0].contains(1)
    return coeffs


def amplitudes(rows, name, cap=False):
    key = PACKETS[name] + ("_cap" if cap else "")
    result = [acb(*(interval(bounds) for bounds in row[key])) for row in rows]
    return [z.conjugate() for z in result] if name == "away" else result


def evolve(c, r, time):
    return [z * acb(0, frequency * real(time)).exp() for z, frequency in zip(c, r)]


def compute(control, higher):
    lower = Detector(load_lines(DIR, higher, control))
    upper = Detector(load_lines(UPPER_DIR, higher, control))
    n = len(lower.r)
    raw = published()[:n]
    assert [row["label"] for row in lower.rows] == [row["maass_label"] for row in raw]
    assert all(all(a[key] == b[key] for key in ("label", "r", "plain", "phase"))
               for a, b in zip(lower.rows, upper.rows))
    a2 = [fourier(row, 2)[1] for row in raw]
    geometry = base.load(base.COUNT)
    assert geometry["prime_order"][0] == 2
    assert all(value.overlaps(interval(box[0]))
               for value, box in zip(a2[:8], geometry["coefficient_intervals"]))
    bound = 3 / arb(2).sqrt()
    assert all(abs(value) < bound for value in a2)
    if higher:
        filename = "current_higher" + ("_control" if control else "") + ".json"
        budgets = base.load(DIR / filename)["remaining_moments"]
    else:
        budgets = {k: v["final"] for k, v in base.load(EXT)["summary"].items()}

    hecke, paths = {}, {}
    for name, key in PACKETS.items():
        c = amplitudes(lower.rows, name)
        r = lower.r
        rc = [frequency*z for frequency, z in zip(r, c)]
        weights = [frequency*abs(z)**2 for frequency, z in zip(r, c)]
        total = sum(weights)
        budget = budgets[key]
        T, m1, m2 = [interval(budget[k]) for k in ("remaining_spatial",
                     "remaining_frequency_first_moment", "remaining_frequency_second_moment")]
        full_norm = total + m1
        theta = (m1/full_norm).intersection(interval(budget["remaining_conserved"]))
        assert 0 < theta and theta < 1
        mean = sum(w*h for w, h in zip(weights, a2)) / total
        # Extreme tail eigenvalues give endpoints monotone in omitted charge.
        tail_cap = theta.upper()
        full_mean = (1-tail_cap)*mean + symmetric(tail_cap*bound)
        hecke[name] = dict(projected=out(mean), all_modes=out(full_mean),
                           omitted_charge_fraction=out(theta),
                           mode_contributions=[out(w*h/total) for w,h in zip(weights,a2)])
        beta = arb(35) if n == 20 else (m1.lower()/T.upper()).mid()
        error = root_upper(m2-2*beta*m1+beta**2*T)
        regions = []
        for h, detector in ((F(3,2), lower), (F(7,4), upper)):
            d = amplitudes(detector.rows, name, cap=True)
            q0 = initial_region_charge(initial_cap_mass(h), c, d, rc, beta, error)
            regions.append((detector.b, q0))
        samples = []
        for t in TIMES:
            v = evolve(c, r, t)
            rv = [frequency*z for frequency,z in zip(r,v)]
            nt = dot(v, rv).real
            assert nt.overlaps(total)
            assert (dot(v,[h*z for h,z in zip(a2,rv)]).real/nt).overlaps(mean)
            row = {}
            for tag, (matrix, q0) in zip(("lower", "upper"), regions):
                q, allq = region_charge(matrix, v, rv, beta, error, T, m1, m2)
                if not t:
                    allq = allq.intersection(q0)
                projected = q / total
                change = (allq-q0)/full_norm if t else arb(0)
                initial = interval(samples[0][tag]["projected_charge"]) if t else projected
                row[tag] = dict(projected_charge=out(projected), all_charge=out(allq/full_norm),
                                projected_transfer=out(projected-initial) if t else out(arb(0)),
                                all_transfer=out(change))
            samples.append(row)
        paths[name] = samples
    assert hecke["toward"] == hecke["away"]
    return dict(cutoff=n, control=control, hecke=hecke, paths=paths)


def assemble(cases):
    old = base.load(UPPER_DIR / "comparison.json")["packets"]
    result = dict(times=[str(t) for t in TIMES], hecke={}, packets={})
    for name in PACKETS:
        def combined(field, group):
            return intersection(*(c["hecke"][name][field] for c in group))
        h = {}
        for n in (20, 40):
            group = [c for c in cases if c["cutoff"] == n]
            h[str(n)] = {k:combined(k, group) for k in
                         ("projected","all_modes","omitted_charge_fraction")}
            h[str(n)]["mode_contributions"] = [
                intersection(*(c["hecke"][name]["mode_contributions"][j] for c in group))
                for j in range(n)]
        h["all_modes"] = intersection(h["20"]["all_modes"], h["40"]["all_modes"])
        result["hecke"][name] = h
        checks = {v["time"]:v for v in old[name]}
        samples = []
        for i, t in enumerate(TIMES):
            row = {}
            for tag in ("lower", "upper"):
                region = {}
                for field in ("projected_charge", "projected_transfer","all_charge","all_transfer"):
                    group = cases[:2] if field.startswith("projected") else cases
                    region[field] = intersection(*(c["paths"][name][i][tag][field] for c in group))
                if str(t) in checks:
                    previous = checks[str(t)]
                    ref = previous["lower"]["transport"] if tag == "lower" else previous["upper_transport"]
                    region["all_transfer"] = intersection(region["all_transfer"], ref["all_modes"])
                    norm_fraction = interval(h["20"]["omitted_charge_fraction"])
                    assert (interval(region["projected_transfer"])*(1-norm_fraction)).overlaps(interval(ref["twenty"]))
                row[tag] = region
            samples.append(row)
        result["packets"][name] = samples
    for key in ("20","40","all_modes"):
        boost, plain = (result["hecke"][k][key] for k in ("toward","original"))
        result.setdefault("boost_minus_original", {})[key] = (
            subtract(boost,plain) if key == "all_modes" else
            {f:subtract(boost[f],plain[f]) for f in ("projected","all_modes")})
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    ctx.prec = 320
    cases = [compute(control,higher) for higher in (False,True) for control in (False,True)]
    result = assemble(cases)
    sources = [LOW, RECORDS, HIGH, EXT, base.COUNT, UPPER_DIR/"comparison.json",
               DIR/"current_higher.json",DIR/"current_higher_control.json",
               base.ROOT/"packet_scattering_protocol.txt"]
    sources += [p for folder in (DIR, UPPER_DIR) for p in sorted(folder.glob("traces*.json"))]
    result["source_hashes"] = {str((base.ROOT/p).relative_to(base.ROOT)):base.digest(p) for p in sources}
    if not args.check:
        DEST.mkdir(exist_ok=True)
    write_or_check(DEST/"comparison.json",result,args.check)
    print("All time-dependent Hecke checks and archived detector comparisons passed.")
    print("Complete boosted minus original:", result["boost_minus_original"]["all_modes"])
