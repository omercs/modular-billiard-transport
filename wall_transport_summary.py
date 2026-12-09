"""Summarize certified wall shifts and plot their finite-window enclosures."""
import json
import os
import tempfile
from fractions import Fraction as F
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR",str(Path(tempfile.gettempdir())/"zeta-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import initial_packet_weights as base
from wall_transport import GRIDS, OUT, PACKETS, WINDOWS


def main():
    cert=base.load(OUT/"certificate.json")
    estimates={g:{s:base.load(OUT/f"{g}_{s:+d}.json") for s in (-1,0,1)} for g in GRIDS}
    assert all(np.isfinite(v) for grid in estimates.values() for packet in grid.values()
               for k in PACKETS for row in packet[k].values() for v in row)
    results={}
    for name in PACKETS:
        rows=[]
        for j,window in enumerate(WINDOWS):
            projections={s:estimates["deep"][s][name]["40"][j] for s in (-1,0,1)}
            row=dict(window=list(window),estimate_percent={str(s):100*q for s,q in projections.items()},
                     maximum_fine_deep_gap_pp=max(abs(q-estimates["fine"][s][name]["40"][j])*100
                                                     for s,q in projections.items()),
                     maximum_coarse_deep_gap_pp=max(abs(q-estimates["coarse"][s][name]["40"][j])*100
                                                       for s,q in projections.items()))
            row["certified_percent"]={k:base.display(tuple(100*F(x) for x in v))
                                      for k,v in cert["full"][name][j].items()}
            row["certified_difference_pp"]={k:base.display(tuple(100*F(x) for x in v))
                                            for k,v in cert["differences"][name][j].items()}
            row["estimated_difference_pp"]={k:100*(projections[s]-projections[0])
                                            for k,s in (("lower",-1),("raised",1))}
            row["estimated_difference_pp"]["raised_minus_lower"]=100*(projections[1]-projections[-1])
            rows.append(row)
        results[name]=rows
    (OUT/"summary.json").write_text(json.dumps(results,indent=2)+"\n")
    fig,axes=plt.subplots(1,3,figsize=(11,3.7),sharey=True,layout="constrained")
    colors=("#394b5a","#b44726","#007c7a")
    y=np.arange(3)[::-1]
    tags=("lower","raised","raised_minus_lower")
    for ax,tag,title in zip(axes,tags,("Lowered − modular","Raised − modular","Raised − lowered")):
        for pos,(name,col) in enumerate(zip(PACKETS,colors)):
            row=results[name][0]
            lo,hi=map(float,row["certified_difference_pp"][tag])
            v=row["estimated_difference_pp"][tag]
            ax.hlines(y[pos],lo,hi,color=col,lw=2)
            ax.vlines([lo,hi],y[pos]-.07,y[pos]+.07,color=col)
            ax.plot(v,y[pos],"o",color=col,markersize=6)
        ax.axvline(0,lw=1,ls="--",color="#666")
        ax.set(title=title,ylim=(-.5,2.5),yticks=y,yticklabels=["Original","Toward cusp","Away from cusp"])
        ax.grid(axis="x",alpha=.15)
        ax.spines[["top","right","left"]].set_visible(False)
    ends=[float(e) for rows in results.values() for v in rows[0]["certified_difference_pp"].values() for e in v]
    limit=np.ceil(max(abs(v) for v in ends)*20)/20
    for ax in axes:
        ax.set_xlim(-limit*1.04,limit*1.04)
    fig.suptitle("Change in mean charge above y = 1.75, model time 32–160")
    fig.supxlabel("Percentage points of total charge     •     Dot = 40-mode estimate, bar = full-spectrum enclosure",fontsize=10)
    fig.savefig(OUT/"wall_transport.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    main()
