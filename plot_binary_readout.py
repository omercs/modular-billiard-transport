"""Analytic interference fringe for the two-mode billiard experiment."""
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR",str(Path(tempfile.gettempdir())/"zeta-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

folder = Path(__file__).resolve().parent/"results_packet_scattering"
data = json.loads((folder/"binary_readout.json").read_text())["modal"]
gap = np.mean(np.array(data["gap"],dtype=float))
fair = np.pi/(2*gap)
t = np.linspace(0,4*fair,401)
p = (1+np.cos(t*gap))/2
fig,ax = plt.subplots(figsize=(7.8,3.5),layout="constrained")
ax.plot(t,p,color="#176474",lw=2.4,label="Port A")
ax.plot(t,1-p,color="#b44e35",lw=2,ls="--",label="Port B")
ax.axhline(.5,color="#8c9292",lw=.8)
ax.scatter([fair],[.5],zorder=3,s=40,color="#2c3940")
ax.annotate("50/50",(fair,.5),xytext=(14,12),textcoords="offset points")
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.set(xlim=(0,4*fair),ylim=(-.04,1.05),yticks=[0,.25,.5,.75,1],
       xlabel="Billiard model time τ",ylabel="Probability per preparation",
       title="Two billiard modes recombined at an ideal detector")
ax.spines[["right","top"]].set_visible(False)
ax.legend(loc="upper right",frameon=False,bbox_to_anchor=(1.15,1.04))
fig.savefig(folder/"binary_readout.png",dpi=160)
plt.close(fig)
