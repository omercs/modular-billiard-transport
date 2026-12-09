"""Summarize the two already frozen witnesses and test a published eigenvalue."""
import hashlib
import json
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_seventh_cutoffs"
# First 30 decimals of entry 10 in Table 1, Booker–Strömbergsson–Venkatesh.
# This lookup is post-fit and is never imported by the constructor or verifier.
BSV_PREFIX = "379.904074001136400040617591857376"


def load(path):
    return json.loads(path.read_text())


def band_sum(bands, names, field):
    return [str(sum(F(bands[name][field][end]) for name in names)) for end in (0, 1)]


def summarize():
    published = [F(BSV_PREFIX), F(BSV_PREFIX) + F(1, 10**30)]
    protocol = ROOT / 'seventh_cutoff_protocol.txt'
    protocol_hash = hashlib.sha256(protocol.read_bytes()).hexdigest()
    records = []
    for y in (7, 8):
        folder = OUT / f"Y{y}"
        v = load(folder / "verification.json")
        if v["protocol_hash"] != protocol_hash or v["height"] != y or v["state"] != 7:
            raise ValueError(f"Protocol mismatch at height {y}")
        fixed_quarter = ["27/4 to 7"]
        fixed_half = ["13/2 to 27/4", "27/4 to 7"]
        top_quarter = fixed_quarter if y == 7 else ["31/4 to 8"]
        top_half = fixed_half if y == 7 else ["15/2 to 31/4", "31/4 to 8"]
        names = dict(top_quarter=top_quarter, top_half=top_half,
                     fixed_6_75_to_7=fixed_quarter, fixed_6_5_to_7=fixed_half)
        groups = {name: {f: band_sum(v["bands"], pieces, f) for f in ("share", "absolute")}
                  for name, pieces in names.items()}
        interval = list(map(F, v["eigenvalue_interval"]))
        if not interval[0] < published[0] < published[1] < interval[1]:
            raise ValueError(f"Published eigenvalue bin falls outside interval at height {y}")
        timing = load(folder / "timing.json")
        records.append(dict(height=y, candidate_sha256=v["candidate_hash"], raw_upper=v["raw_upper"],
                            squared_leakage_upper=v["squared_leakage_upper"], gate=v["meets_state8_screen"],
                            centered_variance_upper=v["bounds"]["variance"], gap_lower=v["bounds"]["gap"],
                            neighbours=[v["lower_neighbour_upper"], v["upper_neighbour_lower"]],
                            grouped_bands=groups, holdout=v["holdout"], eigenvalue_interval=v["eigenvalue_interval"],
                            eigenvalue_width=str(interval[1]-interval[0]), contains_bsv_prefix_bin=True, timing=timing))
    y7, y8 = records
    if y7["neighbours"] != y8["neighbours"] or (y7["gate"], y8["gate"]) != (False, True):
        raise ValueError("Frozen neighbours or comparison outcomes changed")
    old = list(map(F, y7["eigenvalue_interval"]))
    new = list(map(F, y8["eigenvalue_interval"]))
    if not old[0] < new[0] < new[1] < old[1]:
        raise ValueError("State-seven eigenvalue intervals fail nesting")
    ratios = {k: float(F(y7[k])/F(y8[k])) for k in ('raw_upper','squared_leakage_upper')}
    return dict(state=7, threshold="1.02e-14", protocol_sha256=protocol_hash, results=records,
                ratio_Y7_over_Y8_approx=ratios, bsv_source="https://math.stanford.edu/~akshay/research/bsv.pdf",
                bsv_table_full_spectrum_ordinal=10, bsv_prefix_bin=list(map(str,published)))


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
