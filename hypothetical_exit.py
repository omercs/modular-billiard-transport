"""Compare four full-transmission angular matching rules with interval arithmetic."""
import argparse
from fractions import Fraction as F
from dataclasses import dataclass

import initial_packet_weights as base
from flint import arb, ctx
from check_height_current import intersection, subtract
from height_current import Detector, apply, dot, length2, region_residual
from height_current_spectrum import interval, out, write_or_check
from packet_binary_readout import PRIME_CERT, cap_click
from packet_scattering import PACKETS, amplitudes, evolve
from phase_published_modes import real
from three_detector import HEIGHTS, LOWER, UPPER_DIR, matrix, strip_path
from two_detector_balance import load_lines
from two_detector_strip import trace_file

MEAN = F(3, 8)
OFFSET = F(1, 4)
WAITS = (F(1, 8), F(3, 8))
CONTROL = "results_three_detector/comparison.json"
PROTOCOL = "hypothetical_exit_protocol.txt"
DEST = base.ROOT / "results_hypothetical_exit" / "comparison.json"


def average(a, b):
    return base.display(tuple((F(x) + F(y)) / 2 for x, y in zip(a, b)))


@dataclass
class StripCap:
    b: list

    def cap_residual(self, v):
        return region_residual(self.b, v)


def detectors(n, control):
    lower, upper = [Detector(load_lines(folder, n == 40, control)) for folder in (LOWER, UPPER_DIR)]
    assert len(lower.r) == len(upper.r) == n
    assert all(all(a[key] == b[key] for key in ("label", "r", "phase", "plain"))
               for a, b in zip(lower.rows, upper.rows))
    # Only the cap matrix and its projector residual enter the click calculation.
    # Recover the middle cap from both independent strip-volume enclosures.
    strips = [base.load(strip_path(i, control)) for i in range(2)]
    assert all(s["heights"] == list(map(str, HEIGHTS[i:i+2])) for i, s in enumerate(strips))
    lo, hi = [matrix(s, n) for s in strips]
    middle = [[(lower.b[i][j] - lo[i][j]).intersection(upper.b[i][j] + hi[i][j])
               for j in range(n)] for i in range(n)]
    return lower, StripCap(middle), upper


def packet_case(name, dets, theta):
    r = dets[0].r
    c = amplitudes(dets[0].rows, name)
    v = [f.sqrt() * z for f, z in zip(r, c)]
    norm = length2(v).sqrt()
    v = [z / norm for z in v]
    assert length2(v).contains(1) and 0 < theta and theta < 1
    times = sorted({MEAN + w + offset for w in WAITS for offset in (-OFFSET, 0, OFFSET)})
    vectors = {t:evolve(v, r, t) for t in times}
    assert all(length2(vec).contains(1) for vec in vectors.values())
    result = []
    for det in dets:
        clicks = {t:cap_click(det, vec, theta) for t, vec in vectors.items()}
        diag = sum(abs(z)**2 * det.b[i][i] for i, z in enumerate(v))
        # Average over orthogonal sign patterns: every retained cross term cancels.
        count = 1 << (len(v) - 1).bit_length()
        phase_average = arb(0)
        for mask in range(count):
            signs = [-z if (mask & i).bit_count() % 2 else z for i, z in enumerate(v)]
            phase_average += dot(signs, apply(det.b, signs)).real / count
        assert diag.overlaps(phase_average)
        # Extreme high-mode cap fractions 0 and 1; monotone in omitted mass.
        assert 0 < diag and diag < 1
        retained = 1 - theta.upper()
        dephased = base.display((base.bounds(retained * diag)[0],
                                 base.bounds(retained * diag + theta.upper())[1]))
        observations = {}
        for w in WAITS:
            t = MEAN + w
            shifted = [vectors[t-OFFSET], vectors[t+OFFSET]]
            jitter = average(clicks[t-OFFSET], clicks[t+OFFSET])
            direct = sum(dot(x, apply(det.b, x)).real for x in shifted) / 2
            centered = vectors[t]
            kernel = diag
            for i, a in enumerate(centered):
                for j in range(i):
                    factor = (real(OFFSET) * (r[i] - r[j])).cos()
                    kernel += 2 * (a.conjugate() * centered[j]).real * det.b[i][j] * factor
            assert direct.overlaps(kernel)
            observations[str(w)] = dict(jitter=jitter, kernel_residual=out(direct-kernel))
        result.append(dict(dephased=dephased, phase_average_residual=out(phase_average-diag),
                           single_time={str(t):box for t,box in clicks.items()},
                           observations=observations))
    return result


def compatible_fraction(coherent, jitter):
    """Necessary q in [0,1] for q*[coherent gap] to intersect [jitter gap]."""
    lo, hi = map(F, coherent)
    a, b = map(F, jitter)
    assert lo > 0
    left, right = max(F(0), a/hi), min(F(1), b/lo)
    return base.display((left, right)) if left <= right else None


def compute():
    ctx.prec = 384
    archived = base.load(CONTROL)
    assert archived["heights"] == list(map(str, HEIGHTS))
    prime = base.load(PRIME_CERT)["grid_witnesses"]
    sources = [CONTROL, PRIME_CERT, PROTOCOL, "hypothetical_exit.py"]
    cases = []
    for control in (False, True):
        grid = "control" if control else "primary"
        sources += [strip_path(i, control) for i in range(2)]
        sources += [folder/trace_file(high, control) for folder in (LOWER, UPPER_DIR)
                    for high in (False, True)]
        for n in (20, 40):
            dets = detectors(n, control)
            packets = {name:packet_case(name, dets, interval(prime[str(n)][grid][name]["omitted_charge"]))
                       for name in PACKETS}
            cases.append(dict(grid=grid, cutoff=n, packets=packets))

    rows, lookup = [], {}
    for idx, h in enumerate(HEIGHTS):
        for name in PACKETS:
            witnesses = [c["packets"][name][idx] for c in cases]
            times = {}
            for t in witnesses[0]["single_time"]:
                boxes = [w["single_time"][t] for w in witnesses]
                if t in archived["times"]:
                    boxes.append(archived["packets"][name][archived["times"].index(t)]["caps"][idx]["click"])
                times[t] = intersection(*boxes)
            steady = intersection(*(w["dephased"] for w in witnesses))
            for wait in WAITS:
                t = MEAN + wait
                jitter = intersection(average(times[str(t-OFFSET)], times[str(t+OFFSET)]),
                                      *(w["observations"][str(wait)]["jitter"] for w in witnesses))
                coherent = times[str(t)]
                vals = dict(coherent=coherent, dephased=steady, half=average(coherent, steady), jitter=jitter)
                assert all(0 <= F(box[0]) <= F(box[1]) <= 1 for box in vals.values())
                lookup[name, h, wait] = vals
                rows.append(dict(height=str(h), wait=str(wait), packet=name, clicks=vals))

    gaps = []
    for wait in WAITS:
        for h in HEIGHTS:
            a, b = (lookup[name, h, wait] for name in ("toward", "away"))
            intersection(a["dephased"], b["dephased"])
            coherent, jitter = [subtract(a[k], b[k]) for k in ("coherent", "jitter")]
            half = average(coherent, [0, 0])
            intersection(half, subtract(a["half"], b["half"]))
            gaps.append(dict(height=str(h), wait=str(wait), coherent=coherent, jitter=jitter,
                             dephased=["0","0"], half=half,
                             compatible_q=compatible_fraction(coherent, jitter)))
        for name in PACKETS:
            for key in ("coherent", "jitter", "dephased", "half"):
                vals = [lookup[name, h, wait][key] for h in HEIGHTS]
                assert all(F(upper[1]) < F(lower[0]) for lower,upper in zip(vals, vals[1:]))
    fit = next(row["compatible_q"] for row in gaps if row["height"] == "13/8" and row["wait"] == "1/8")
    for row in gaps:
        other = row["compatible_q"]
        row["compatible_with_primary_fit"] = bool(fit and other and
            max(F(fit[0]), F(other[0])) <= min(F(fit[1]), F(other[1])))
    # Secondary check with the unboosted preparation. Any common-fraction mixture
    # of the coherent and fully dephased channels lies in their convex hull.
    p = lookup["original", F(13,8), WAITS[0]]
    hull = base.display((min(F(p[k][0]) for k in ("coherent", "dephased")),
                         max(F(p[k][1]) for k in ("coherent", "dephased"))))
    source_hashes = {str((base.ROOT/path).relative_to(base.ROOT)):base.digest(path) for path in sources}
    for name, digest in archived["sources"].items():
        if name in source_hashes:
            assert source_hashes[name] == digest
    return dict(mean_transit=str(MEAN), offsets=["-1/4", "1/4"], waits=list(map(str, WAITS)),
                probabilities=rows, kick_gaps=gaps, cutoffs_and_grids=cases,
                original_midpoint_check=dict(phase_mixture_hull=hull, jitter=p["jitter"],
                                             hull_minus_jitter=subtract(hull,p["jitter"])),
                inputs=source_hashes)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with verification assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = compute()
    if not args.check:
        DEST.parent.mkdir(exist_ok=True)
    write_or_check(DEST, result, args.check)
    print("Verified" if args.check else "Saved", DEST)
