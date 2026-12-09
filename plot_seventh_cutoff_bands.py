"""Plot certified centered residual contributions in identical physical bands."""
import json
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter

ROOT = Path(__file__).resolve().parent / "results_seventh_cutoffs"
COLORS = {7: "#A34923", 8: "#226294"}


def read_bands(height):
    witness = json.loads((ROOT / f"Y{height}" / "verification.json").read_text())
    # Exact endpoints are much closer than the plotted marker size.
    return {k: float(sum(map(Fraction, v["absolute"]))/2) for k, v in witness["bands"].items()}


def draw():
    samples = {h: read_bands(h) for h in (7, 8)}
    bands = list(samples[8])
    labels = ["arc to 2", "2 to 3", "3 to 4", "4 to 5", "5 to 6", "6 to 6.5",
              "6.5 to 6.75", "6.75 to 7", "7 to 7.5", "7.5 to 7.75", "7.75 to 8"]
    if len(bands) != len(labels) or list(samples[7]) != bands[:8]:
        raise ValueError("Unexpected physical band partition")
    fig, ax = plt.subplots(figsize=(8, 5.2), layout="constrained")
    for i, band in enumerate(bands):
        if band in samples[7]:
            ax.plot([samples[8][band], samples[7][band]], [i, i],
                    color="#b5bec3", lw=1.5, zorder=1)
    for y, marker in ((7, "s"), (8, "o")):
        ax.scatter(list(samples[y].values()), range(len(samples[y])), color=COLORS[y],
                   marker=marker, s=44, zorder=2, label=f"Y = {y}")
    ax.set_xscale("log")
    ax.set_xlim(1e-20, 2e-11)
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=11))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(range(len(labels)), labels)
    ax.grid(axis="x", color="#dae0e3", lw=0.7)
    ax.set_axisbelow(True)
    ax.set_xlabel("Band contribution to squared centered residual, divided by trial mass")
    ax.set_ylabel("Physical height band")
    ax.set_title("State seven at two cusp heights", loc="left", weight="bold")
    ax.legend(loc="upper right", frameon=False)
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(ROOT / "residual_by_band.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    draw()
