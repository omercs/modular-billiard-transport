"""Plot the certified cutoff budgets and pointwise internal-time fidelity."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import initial_packet_weights as base
from phase_packet_weights import FIRST, FOLDER


def plot():
    extension=base.load("results_phase_packet/published_extension.json")["summary"]
    time=base.load("results_phase_packet/evolution.json")
    fig,(left,right)=plt.subplots(1,2,figsize=(10.4,4.3),layout="constrained")
    for name,title,color,low in (
        ("plain","Original","#24697e",base.load(FIRST)),
        ("phase","Phase gradient","#bd542f",base.load("results_phase_packet/first_eight.json")),
    ):
        rows=[low]+extension[name]["checkpoints"]
        intervals=100*np.array([r["remaining_conserved"] for r in rows],float)
        x=np.arange(8,8+len(rows))
        left.plot(x,intervals.mean(axis=1),".-",color=color,lw=1.6,label=title)
        left.fill_between(x,*intervals.T,color=color,alpha=.19)
        times=np.arange(101)/100
        intervals=100*np.array(time[name+"_grid"],float)
        right.plot(times,intervals.mean(axis=1),color=color,lw=1.7)
        right.fill_between(times,*intervals.T,color=color,alpha=.22)
    left.axhline(1,color="#606060",ls="--",lw=1)
    left.text(19.95,1.025,"1% remainder",ha="right",fontsize=9,color="#505050")
    left.set(xlabel="Number of odd modes included",ylabel="Remaining conserved norm (%)",
             xticks=[8,9,11,14,17,20],title="How many modes suffice?")
    left.legend(frameon=False)
    right.set(xlabel="Elapsed collapse time Δτ (model units)",ylabel="Squared return overlap (%)",
              ylim=(0,103),title="How much of the initial state returns?")
    fig.suptitle("Same initial shape, different phase",fontsize=15)
    for ax in (left,right):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.15)
    fig.savefig(FOLDER/"packet_comparison.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    plot()
