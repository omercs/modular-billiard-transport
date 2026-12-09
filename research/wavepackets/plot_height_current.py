"""Plot certified detector samples for the three preparations."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fractions import Fraction

from height_current_spectrum import DIR
import initial_packet_weights as base


def main():
    data=base.load(DIR/"comparison.json")["packets"]
    fig,(left,right)=plt.subplots(1,2,figsize=(10.3,4.5),layout="constrained")
    for name,label,color,shift in (("toward","Toward cusp","#c05732",-.010),
                                   ("original","Original","#515866",0),
                                   ("away","Away from cusp","#197786",.010)):
        series=data[name]
        t=np.array([float(Fraction(s["time"])) for s in series])
        for ax,kind,scale in ((left,"J",1),(right,"transport",100)):
            intervals=scale*np.array([[float(a) for a in s[kind]["all_modes"]] for s in series])
            lo,hi=intervals.T
            center=(lo+hi)/2
            ax.errorbar(t+shift,center,yerr=np.maximum(0,[center-lo,hi-center]),
                        fmt="none",ecolor=color,capsize=4,lw=1.7,label=label)
            # At τ=0 some bars collapse to a single point.
            ax.plot(t[0]+shift,center[0],"o",color=color,ms=3)
        right.plot(t+shift,np.mean(intervals,axis=1),":",lw=.9,color=color,alpha=.65)
    left.set(title="Instantaneous current",ylabel="Conserved charge per unit collapse time")
    right.set(title="Net transport since preparation",ylabel="Change in charge above detector (% of total)")
    for ax in (left,right):
        ax.set(xlabel="Collapse time τ",xticks=[0,.125,.25,.5,1],
               xticklabels=["0","⅛","¼","½","1"],xlim=(-.055,1.045))
        ax.axhline(0,color="#777777",lw=.8)
        ax.grid(axis="y",alpha=.16)
        ax.spines[["top","right"]].set_visible(False)
    right.legend(frameon=False,fontsize=9)
    fig.suptitle("Flow across the billiard height y = 1.5",fontsize=15)
    fig.savefig(DIR/"height_current.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    main()
