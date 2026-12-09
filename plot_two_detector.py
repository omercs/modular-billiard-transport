"""Plot signed full-spectrum transfer and strip charge at the sampled times."""
import json
import os
from fractions import Fraction
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "zeta-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent / "results_two_detector"


def main():
    data = json.loads((folder / "comparison.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.3), sharey=True)
    fig.subplots_adjust(left=.071, right=.99, top=.77, bottom=.18, wspace=.1)
    series = [("original", "Original", "#424e5a", "o", 0),
              ("toward", "Kick toward cusp", "#ad4724", "^", -.011),
              ("away", "Kick away from cusp", "#007786", "s", .011)]
    for key, label, color, marker, shift in series:
        for i, ax in enumerate(axes):
            for row in data["packets"][key]:
                t = float(Fraction(row["time"]))
                result = (row["lower"]["transport"], row["upper_transport"], row["storage"])[i]
                lo, hi = [100 * float(value) for value in result["all_modes"]]
                middle = (lo + hi) / 2
                ax.errorbar(t + shift, middle, yerr=(hi-lo)/2, fmt=marker, ms=3.5,
                            capsize=3, lw=1.35, color=color, label=label if t == 0 else None)
    titles = ["Through y = 1.50", "Through y = 1.75", "Change inside the strip"]
    for ax, title in zip(axes, titles):
        ax.set(title=title, xlabel="Model time τ", xticks=[0,.125,.25,.5,1],
               xticklabels=["0","⅛","¼","½","1"], xlim=(-.05,1.05), ylim=(-51,42))
        ax.axhline(0, color="#6e7480", lw=.8, zorder=0)
        ax.grid(axis="y", alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Cumulative change (% of total charge)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5,.94), ncol=3, frameon=False)
    fig.suptitle("Transport through two heights of the cosmological billiard", y=.995, fontsize=15)
    fig.savefig(folder / "two_detector.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
