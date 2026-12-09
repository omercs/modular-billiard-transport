"""One unit of internal-time evolution, with a bound on all omitted phases."""
import argparse
from fractions import Fraction as F

import initial_packet_weights as base
from flint import acb, arb, ctx
from phase_packet_weights import finish
from phase_published_modes import real

EXT = "results_phase_packet/published_extension.json"
PROTOCOL = "results_phase_packet/evolution_protocol.txt"


def survival(summary, freqs, delay):
    known = acb(0)
    norm = arb(0)
    for mode,r in zip(summary["modes"],freqs):
        wlo,whi=map(F,mode["spatial_weight"])
        amplitude=r*real(wlo).union(real(whi))
        norm += amplitude
        known += amplitude*acb(0,delay*r).exp()
    lo,hi=base.bounds(abs(known))
    nlo,nhi=base.bounds(norm)
    tlo,thi=map(F,summary["remaining_frequency_first_moment"])
    lower=max(F(0),lo-thi)/(nhi+thi)
    upper=min(F(1),(hi+thi)/(nlo+tlo))
    return base.display((lower**2,upper**2))


def calculate():
    ctx.prec=256
    ext=base.load(EXT)
    freqs=[(real(a).union(real(b))-real(F(1,4))).sqrt()
           for a,b in base.load(base.COUNT)["eigenvalue_intervals"]]
    freqs += [real(row["r"][0]).union(real(row["r"][1])) for row in ext["records"][1:]]
    out=dict(input_sha256=base.digest(EXT),protocol_sha256=base.digest(PROTOCOL),delay=1)
    for name,s in ext["summary"].items():
        assert len(freqs)==len(s["final"]["modes"])==20
        assert F(survival(s["final"],freqs,0)[1])==1
        out[name]=survival(s["final"],freqs,1)
        assert out[name]==survival(s["final"],freqs,-1)
        # Supplementary visualization. Bounds are pointwise on this grid.
        out[name+"_grid"]=[["1","1"]] + [
            survival(s["final"],freqs,real(F(j,100))) for j in range(1,101)]
        assert out[name+"_grid"][-1]==out[name]
    out["disjoint"]=(F(out["phase"][1])<F(out["plain"][0]) or
                     F(out["plain"][1])<F(out["phase"][0]))
    return out


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    finish(result,"evolution.json",args.check)
    print(result["plain"],result["phase"],"disjoint:",result["disjoint"])
