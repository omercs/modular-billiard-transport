"""Direct volume integrals on the strip, independent of both boundary currents."""
import argparse
from fractions import Fraction as F

import initial_packet_weights as base
from flint import acb, arb, arb_mat, ctx
from height_current_spectrum import H, HIGH, LOW, interval, out, write_or_check
from phase_packet_weights import K
from phase_published_modes import RECORDS, around, disc_error, nodes, real, uniform_tail

UPPER=F(7,4)
DEST=base.ROOT/"results_two_detector"


def trace_file(higher,control):
    return "traces"+("_higher" if higher else "")+("_control" if control else "")+".json"


def volume(control=False,lower=H,upper=UPPER):
    # The primary volume rule uses one panel; the control bisects it.
    if not H <= lower < upper <= UPPER:
        raise ValueError("Strip must lie inside the audited full-width interval [3/2,7/4]")
    order,bits,n=(72,416,22) if control else (76,384,24)
    ctx.prec=bits
    files=[trace_file(higher,control) for higher in (False,True)]
    traces=[row for f in files for row in base.load(DEST/f)["modes"]]
    rows=[s for s in base.load(LOW)["rows"]+base.load(RECORDS)["rows"]+base.load(HIGH)["rows"]
          if s["symmetry"]==1][:40]
    assert [s["maass_label"] for s in rows]==[s["label"] for s in traces] and len(rows)==40
    edges=[lower,(lower+upper)/2,upper] if control else [lower,upper]
    grid=[(y,w) for a,b in zip(edges,edges[1:]) for y,w in nodes(a,b,order)]
    pi2=2*arb.pi()
    horizontal=[2*(1-(-1)**k)/(pi2*k)**3 for k in range(1,n+1)]
    norms=[interval(row["norm_raw"]) for row in traces]
    quad=disc_error(upper-lower,order)
    omitted=uniform_tail(n+1,arb(-9).exp())
    fourier_rows=[]
    packet_overlaps=[]
    for row,norm in zip(rows,norms):
        nu=acb(0,around(row["r"],row["dr"]))
        a=[around(c,e) for c,e in zip(row["coeffs"][1:-1].split(",")[:n],
                                       row["errs"][1:-1].split(",")[:n])]
        weighted=[]
        plain,kick=arb(0),acb(0)
        for y,w in grid:
            kernel=[c*acb(pi2*k*y).bessel_k(nu).real for k,c in enumerate(a,1)]
            factor=(w/(4*y)).sqrt()/norm
            weighted.extend(factor*v for v in kernel)
            signed=w*arb(604800).sqrt()*(y-1)**2*(2-y)**2/y.sqrt()*sum(
                v*s for v,s in zip(kernel,horizontal))
            plain+=signed
            kick+=signed*acb(0,K*(y*2/3).log()).exp()
        fourier_rows.append(weighted)
        allowance=arb(0,(quad+omitted).upper())
        kick=(kick+acb(allowance,allowance))/norm
        packet_overlaps.append(dict(plain=[out((plain+allowance)/norm),["0","0"]],
                                    phase=[out(kick.real),out(kick.imag)]))
    features=arb_mat(fourier_rows)
    product=features*features.transpose()
    gram=[]
    for i,ni in enumerate(norms):
        entries=[]
        for j,nj in enumerate(norms[:i+1]):
            # Projecting onto horizontal harmonics eliminates both mixed
            # tails on this full-width strip. Its hyperbolic area is <1.
            error=(quad+omitted**2)/(ni*nj)
            entries.append(out(product[i,j]+arb(0,error.upper())))
        gram.append(entries)
    return dict(heights=[str(lower),str(upper)],order=order,bits=bits,harmonics=n,
                edges=list(map(str,edges)),gram_lower=gram,partial_overlaps=packet_overlaps,
                inputs={f:base.digest(DEST/f) for f in files},
                source_hashes={f:base.digest(f) for f in (LOW,RECORDS,HIGH)})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control",action="store_true")
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    write_or_check(DEST/("strip_control.json" if args.control else "strip.json"),
                   volume(args.control),args.check)
    print("Verified all 820 strip matrix entries and both packet overlap vectors.")
