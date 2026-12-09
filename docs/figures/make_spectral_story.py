"""Build the README figure with python make_spectral_story.py /path/to/zeros3.

Input: https://www-users.cse.umn.edu/~odlyzko/zeta_tables/zeros3
"""
import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
CERT = HERE.parents[1] / "research/spectral-geometry/results_eighth_height8/prime5/eight_state_summary.json"
TABLE_HASH = "75a1f1a978d5e3eddd16518f661d41a95a40b33782389ba02ec4ed0ce0764807"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zeros3", type=Path)
    raw = parser.parse_args().zeros3.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TABLE_HASH:
        raise ValueError("Expected Odlyzko's zeros3 table as published")
    heights = [Decimal(line.strip()) for line in raw.decode("ascii").splitlines()
               if re.fullmatch(r"\s*\d+\.\d+\s*", line)]
    assert len(heights) == 10_000
    # The table subtracts a common height. Work with its small decimal offsets.
    gaps = [b-a for a, b in zip(heights, heights[1:])]
    assert min(gaps) > 0
    mean = sum(gaps) / len(gaps)
    scaled = [gap / mean for gap in gaps]
    small = sum(s < Decimal("0.2") for s in scaled)

    record = json.loads(CERT.read_text())
    levels = [(float(a)+float(b))/2 for a, b in record["eigenvalue_intervals"]]
    fig, (ladder, hist) = plt.subplots(1, 2, figsize=(9.4, 4.2),
                                      gridspec_kw={"width_ratios":[1, 1.8]}, layout="constrained")
    for i, value in enumerate(levels, 1):
        color = "#186663" if i == 8 else "#364b60"
        ladder.hlines(value, .29, .64, color=color, lw=2.4)
        ladder.text(.24, value, str(i), ha="right", va="center", color=color)
        ladder.text(.69, value, f"{value:.2f}", va="center", color=color)
    ladder.set(xlim=(0, 1.08), ylim=(58, 443))
    ladder.text(.24, 431, "Mode", ha="right", fontsize=9)
    ladder.text(.69, 431, "Level λ", fontsize=9)
    ladder.set_axis_off()
    ladder.set_title("The first eight odd billiard modes", fontsize=12, loc="left", pad=8)

    bins = np.arange(0, 3.21, .1)
    counts, edges = np.histogram(np.array(scaled, dtype=float), bins=bins)
    hist.bar(edges[:-1], counts / (len(gaps)*np.diff(edges)), width=np.diff(edges),
             align="edge", color="#c2d7e2", edgecolor="white", linewidth=.5, label="Zeta data")
    x = np.linspace(0, bins[-1], 500)
    hist.plot(x, 32/np.pi**2*x**2*np.exp(-4*x**2/np.pi), color="#17496b",
              linewidth=2.3, label="GUE surmise")
    hist.plot(x, np.exp(-x), color="#9e4a1c", linewidth=2, linestyle="--", label="Poisson")
    hist.set(xlim=(0, bins[-1]), ylim=(0, 1.12), xlabel="Gap / local mean gap", ylabel="Probability density")
    hist.set_title("9,999 consecutive gaps between high zeta zeros", fontsize=12, loc="left", pad=8)
    hist.spines[["top", "right"]].set_visible(False)
    hist.legend(frameon=False, fontsize=9)
    fig.savefig(HERE / "spectral_story.png", dpi=170, facecolor="white")
    plt.close(fig)
    print(f"{len(gaps)} gaps; mean raw gap {mean:.10f}; first scaled gap {scaled[0]:.6f}; {small} below 0.2")


if __name__ == "__main__":
    main()
