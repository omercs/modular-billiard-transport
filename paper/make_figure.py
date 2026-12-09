"""Draw the signed cap-charge intervals and verify the headline difference."""
from fractions import Fraction
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "research" / "wavepackets" / "results_packet_scattering" / "comparison.json"


def main():
    data = json.loads(ARCHIVE.read_text())
    times = [Fraction(x) for x in data["times"]]
    assert times == [Fraction(j,32) for j in range(65)]
    charges = {
        name: [tuple(100*Fraction(x) for x in row["upper"]["all_charge"])
               for row in data["packets"][name]]
        for name in ("original","toward","away")
    }
    index = times.index(Fraction(1,2))
    left, right = charges["toward"][index], charges["away"][index]
    separation = left[0]-right[1], left[1]-right[0]
    assert Fraction("34.0913") <= separation[0] <= separation[1] <= Fraction("37.2967")
    assert separation[0]/2 > Fraction("17.0456")

    fig, ax = plt.subplots(figsize=(7.6,3.45),layout="constrained")
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#e2e6e5",linewidth=0.7)
    ax.axvline(0.5,color="#687576",linewidth=0.9,linestyle=":")
    styles = (("original","Unkicked","#616776","s"),
              ("toward","Cuspward kick","#00746d","o"),
              ("away","Away kick","#9a451c","^"))
    for name,label,color,marker in styles:
        lows, highs = zip(*charges[name])
        centers = [float((a+b)/2) for a,b in zip(lows,highs)]
        radii = [float((b-a)/2) for a,b in zip(lows,highs)]
        ax.errorbar(list(map(float,times)),centers,yerr=radii,fmt=marker,ms=2.1,
                    linestyle="none",color=color,elinewidth=0.85,capsize=1.45,
                    capthick=0.8,label=label)
    ax.set(xlim=(-0.035,2.035),xlabel="Internal time τ",
           ylabel="Signed charge above y = 1.75 (% of total)")
    ax.xaxis.set_major_locator(MultipleLocator(0.25))
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(loc="upper center",bbox_to_anchor=(0.5,1.15),ncol=3,frameon=False,fontsize=9)
    fig.savefig(HERE/"cusp_charge.png",dpi=220,facecolor="white")
    print("Separation at τ=1/2 in percentage points:", *separation)


if __name__ == "__main__":
    main()
