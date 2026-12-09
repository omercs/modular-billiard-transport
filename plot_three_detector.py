"""Plot the full-spectrum signed cap charge and click probability at five sampled times."""
import json
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    folder = Path(__file__).resolve().parent/"results_three_detector"
    data = json.loads((folder/"comparison.json").read_text())
    times = [float(Fraction(t)) for t in data["times"]]
    styles = (("original","Original","#626978","s"),
              ("toward","Cuspward kick","#00766d","o"),("away","Away kick","#a64b16","^"))
    fig,axes = plt.subplots(2,3,figsize=(10.3,5.3),sharex=True,sharey=True)
    for row,(field,label) in enumerate((("charge","Signed charge (% of total)"),
                                         ("click","Cap click probability (%)"))):
        for col,height in enumerate(data["heights"]):
            ax = axes[row,col]
            if row == 0:
                ax.set_title(f"Height {float(Fraction(height)):g}",fontsize=12)
            for name,legend,color,symbol in styles:
                pairs = [tuple(100*Fraction(z) for z in sample["caps"][col][field])
                         for sample in data["packets"][name]]
                mid = [float((lo+hi)/2) for lo,hi in pairs]
                radii = [float((hi-lo)/2) for lo,hi in pairs]
                ax.errorbar(times,mid,yerr=radii,fmt=symbol,ms=3.5,capsize=3,
                            color=color,linestyle="none",label=legend)
            ax.set(xlim=(-0.045,1.06),ylim=(-1,78),xticks=times,yticks=(0,20,40,60))
            ax.set_axisbelow(True)
            ax.grid(axis="y",color="#dfe6e5")
            ax.spines[["top","right"]].set_visible(False)
            if col==0:
                ax.set_ylabel(label)
            if row==1:
                ax.set_xticks(times,["0","⅛","¼","½","1"])
                ax.set_xlabel("Internal time τ")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",ncol=3,frameon=False)
    fig.tight_layout(rect=(0,0,1,0.91))
    fig.savefig(folder/"charge_and_click.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    main()
