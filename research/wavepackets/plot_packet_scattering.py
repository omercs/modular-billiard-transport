"""Plot forty-mode height profiles with their signed-density audit."""
import json
import os
from fractions import Fraction
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir())/"zeta-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np

DEST = Path(__file__).resolve().parent/"results_packet_scattering"
STYLES = [("original","Original","#31475b"),("toward","Kick toward cusp","#b94728"),
          ("away","Kick away from cusp","#007d79")]


def main():
    density = json.loads((DEST/"height_profiles_40.json").read_text())
    audit = json.loads((DEST/"density_sign_audit.json").read_text())
    curves = json.loads((DEST/"comparison.json").read_text())
    y = np.array([float(Fraction(v)) for v in density["heights"]])
    t = np.array([float(Fraction(v)) for v in density["times"]])
    fig = plt.figure(figsize=(11.2,7.7), layout="constrained")
    outer = fig.add_gridspec(3,1, height_ratios=[1.08,.22,1])
    top = outer[0].subgridspec(1,4,width_ratios=[1,1,1,.045])
    cmap = LinearSegmentedColormap.from_list("charge",
                      ["#fcfbf7","#e3e6cd","#8ac2ae","#42878f","#264765","#18213b"])
    cmap.set_under("#b94670")
    cmap.set_bad("#c8cbd1")
    color_scale = Normalize(0,5.5)
    for j,(key,label,color) in enumerate(STYLES):
        ax = fig.add_subplot(top[0,j])
        bounds = np.array(density["density_per_log_y"][key],dtype=float)
        grid = np.ma.masked_where((bounds[:,:,0] <= 0) & (bounds[:,:,1] >= 0),
                                  np.mean(bounds,axis=2))
        mesh = ax.pcolormesh(t,y,grid,cmap=cmap,norm=color_scale,shading="nearest",
                             rasterized=True)
        ax.set(xlim=(0,2),ylim=(1,3),title=label,xticks=[0,.5,1,1.5,2],
               yticks=[1,1.5,2,2.5,3],xlabel="Model time τ")
        ax.axhline(1.75,color="#3e4650",ls="--",lw=.8)
        if j == 0:
            ax.set_ylabel("Billiard height y")
        else:
            ax.tick_params(labelleft=False)
    cax = fig.add_subplot(top[0,3])
    top_max = max(float(v[1]) for grid in density["density_per_log_y"].values()
                  for row in grid for v in row)
    fig.colorbar(mesh,cax=cax,extend="both" if top_max>5.5 else "min",label="Charge per log height")
    caption = fig.add_subplot(outer[1])
    caption.axis("off")
    later = [audit["counts"][key]["later"] for key,_,_ in STYLES]
    overlap = sum(x["both_negative"] for x in later)
    originals = sum(x["negative20"] for x in later)
    caption.text(.01,.55,
        "Magenta marks negative samples of the 40-mode projection. At τ = 0 the exact density vanishes at y = 1 and y ≥ 2.\n"
        f"For τ > 0, {overlap} of {originals} previously negative samples stay negative, including the away kick near τ = 0.8 and the original near τ = 1.1.\n"
        "The full-spectrum bounds at these pockets include zero.",
        fontsize=9.3,ha="left",va="center",linespacing=1.45)
    ax = fig.add_subplot(outer[2])
    for key,label,color in STYLES:
        series = [row["upper"] for row in curves["packets"][key]]
        lo,hi = 100*np.array([row["all_charge"] for row in series],dtype=float).T
        proj = 100*np.mean(np.array([row["projected_charge"] for row in series],dtype=float),axis=1)
        ax.vlines(t,lo,hi,linewidth=1.5,color=color,alpha=.75)
        ax.plot(t,proj,color=color,lw=1.35,label=label)
    ax.set(xlabel="Model time τ",ylabel="% of total charge",xlim=(0,2),ylim=(0,48),
           title="Charge above y = 1.75",xticks=[0,.25,.5,.75,1,1.25,1.5,1.75,2])
    ax.grid(axis="y",alpha=.2)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(frameon=False,loc="upper left",ncol=3,fontsize=9)
    ax.text(1,.97,"20-mode curves     Full-spectrum interval bars",ha="right",va="top",
            transform=ax.transAxes,fontsize=8,color="#46535c")
    fig.suptitle("Cusp excursions of the packets  •  40-mode density profiles",fontsize=15)
    fig.savefig(DEST/"cusp_evolution.png",dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
