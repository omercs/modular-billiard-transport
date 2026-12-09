"""Render certified exit observables from the saved comparison."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

folder = Path(__file__).resolve().parent / "results_hypothetical_exit"
data = json.loads((folder / "comparison.json").read_text())
colors = {"toward":"#007c69", "away":"#ad422e", "original":"#405679"}
rules = [("coherent","Fixed transit"), ("jitter","Uncertain transit"),
         ("half","Half dephased"), ("dephased","Fully dephased")]


def draw_interval(ax, y, pair, color):
    lo, hi = [100 * float(x) for x in pair]
    ax.plot([lo, hi], [y, y], color=color, lw=3.2, solid_capstyle="round")
    ax.vlines([lo, hi], y-.06, y+.06, color=color, lw=1)


fig, (left, right) = plt.subplots(1, 2, figsize=(11.8, 5.4))
fig.subplots_adjust(left=.145, right=.965, bottom=.21, top=.73, wspace=.47)
fig.suptitle("Which features of the incoming wave survive the join?", x=.05, y=.96,
             ha="left", fontsize=18, fontweight="bold")
fig.text(.05,.87,"Two copies of the modular billiard with full transmission. Bars show full-spectrum bounds.",
         fontsize=11, color="#414954")

for row in data["probabilities"]:
    if row["height"] == "13/8" and row["wait"] == "1/8":
        name = row["packet"]
        dy = {"toward":.19, "original":0, "away":-.19}[name]
        for i, (key, label) in enumerate(rules):
            draw_interval(left, 3-i+dy, row["clicks"][key], colors[name])
left.set_yticks(range(4), [label for _,label in reversed(rules)])
left.set_xlabel("Probability of a click (%)")
left.set_title("Middle detector, 1/8 after exit", loc="left", pad=12, fontsize=12)
left.set_xlim(0,60)
left.set_ylim(-.55,3.55)
legend = [Line2D([0],[0], color=colors[key], lw=3, label=label)
          for key,label in (("toward","Toward cusp"),("original","Unkicked"),("away","Away"))]
left.legend(handles=legend, loc="upper center", bbox_to_anchor=(.48,-.19), ncol=3,
            frameon=False, fontsize=9, handlelength=1)

primary = next(r for r in data["kick_gaps"] if r["wait"]=="1/8" and r["height"]=="13/8")
right.axvspan(*(100*float(x) for x in primary["compatible_q"]), color="#dfebfa")
labels = []
for i, row in enumerate(data["kick_gaps"]):
    height = {"3/2":"1.50","13/8":"1.625","7/4":"1.75"}[row["height"]]
    labels.append(f"{row['wait']}   ·   {height}")
    draw_interval(right, 5-i, row["compatible_q"],
                  "#405679" if row["compatible_with_primary_fit"] else "#ad422e")
right.set_yticks(range(6), reversed(labels))
right.axhline(2.5, color="#c5cbd3", lw=.8)
right.set_title("Intact fraction compatible with each kick gap", loc="left", pad=12, fontsize=12)
right.set_xlim(74,100)
right.set_ylim(-.55,5.55)
right.set_xlabel("Intact packets in a dephasing mixture (%)")
right.text(.01,-.22,"Rows give exit wait and detector height. Shading marks the middle-detector fit.",
           transform=right.transAxes, fontsize=8.7, color="#414954", wrap=True)
for ax in (left,right):
    ax.spines[["left","right","top"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.grid(axis="x", color="#e6e8eb", lw=.7)
    ax.set_axisbelow(True)
fig.savefig(folder/"exit_comparison.png", dpi=165, bbox_inches="tight", pad_inches=.22)
