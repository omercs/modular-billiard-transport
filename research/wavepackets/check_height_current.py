"""Independent cap-Gram integrals, two-grid checks and final enclosures."""
import argparse
from fractions import Fraction as F

import initial_packet_weights as base
from flint import acb, arb, ctx
from height_current import Detector
from height_current_spectrum import DIR, H, HIGH, LOW, interval, out, write_or_check
from phase_published_modes import RECORDS, around, disc_error, nodes, real, uniform_tail


def intersection(*boxes):
    lo=max(F(v[0]) for v in boxes)
    hi=min(F(v[1]) for v in boxes)
    assert lo<=hi
    return base.display((lo,hi))


def subtract(left,right):
    return base.display((F(left[0])-F(right[1]),F(left[1])-F(right[0])))


def cap_pair(raw,i,j,traces,green):
    # Check the sign, factors and hyperbolic line element of the boundary
    # Wronskian using an integral through the entire cusp instead.
    ctx.prec=352
    n=24
    order=72
    r=[]; coeff=[]; norms=[]
    for k in (i,j):
        row=raw[k]
        nu=acb(0,around(row["r"],row["dr"]))
        r.append(nu)
        a=[around(v,e) for v,e in zip(row["coeffs"][1:-1].split(","),row["errs"][1:-1].split(","))]
        coeff.append(a)
        scale=real(H).sqrt()*acb(2*arb.pi()*real(H)).bessel_k(nu).real
        norm=scale/interval(traces[k]["u"][0])
        assert norm>0
        norms.append(norm)
    total=arb(0)
    for scale in (1,2,4,8):
        for p in range(4):
            start,stop=F(scale*(4+p),4),F(scale*(5+p),4)
            if start<H:
                continue
            for y,w in nodes(start,stop,order):
                arg=2*arb.pi()*y
                series=arb(0)
                for l in range(1,n+1):
                    z=acb(arg*l)
                    series+=coeff[0][l-1]*coeff[1][l-1]*z.bessel_k(r[0]).real*z.bessel_k(r[1]).real
                total+=w*series/(4*y)
    total=(total+arb(0,disc_error(F(29,2),order)))/(norms[0]*norms[1])
    missing=uniform_tail(n+1,arb(-5).exp())+uniform_tail(1,arb(-96).exp())
    a,b=(missing/v for v in norms)
    total+=arb(0,(a+b+a*b).upper())
    assert total.overlaps(green)
    return dict(pair=[i+1,j+1],cap_integral=out(total),boundary_formula=out(green))


def calculate():
    ctx.prec=256
    primary=base.load(DIR/"current.json")
    control=base.load(DIR/"current_control.json")
    high=base.load(DIR/"current_higher.json")
    high2=base.load(DIR/"current_higher_control.json")
    t=base.load(DIR/"traces.json")
    t["modes"]+=base.load(DIR/"traces_higher.json")["modes"]
    det=Detector(t)
    raw=[s for s in base.load(LOW)["rows"]+base.load(RECORDS)["rows"]+base.load(HIGH)["rows"] if s["symmetry"]==1]
    pairs=[cap_pair(raw,i-1,j-1,t["modes"],det.b[i-1][j-1]) for i,j in ((1,2),(7,8),(19,20),(39,40))]
    packets={}
    for key in primary["packets"]:
        results=[]
        for packets4 in zip(*(s["packets"][key]["samples"] for s in (primary,control,high,high2))):
            p,c,h,g=packets4
            assert len({z["time"] for z in packets4})==1
            outrow=dict(time=p["time"])
            for kind in ("J","transport"):
                twenty=intersection(p[kind+"20"],c[kind+"20"])
                forty=intersection(h[kind+"40"],g[kind+"40"])
                full=intersection(*(z[kind] for z in packets4))
                err="J_minus_J20" if kind=="J" else "transport_minus_20"
                tail20=intersection(p[err],c[err],subtract(full,twenty))
                outrow[kind]=dict(twenty=twenty,forty=forty,all_modes=full,
                                  omitted_above_twenty=tail20)
            results.append(outrow)
        packets[key]=results
    assert F(packets["toward"][2]["transport"]["all_modes"][0])>0
    assert F(packets["away"][2]["transport"]["all_modes"][1])<0
    assert F(packets["original"][2]["transport"]["all_modes"][1])<0
    return dict(height=str(H),packets=packets,cap_gram_checks=pairs,
                data_sha256={k:base.digest(DIR/k) for k in
                    ("current.json","current_control.json","current_higher.json","current_higher_control.json")})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--check",action="store_true")
    par=args.parse_args()
    write_or_check(DIR/"comparison.json",calculate(),par.check)
    print("Checked grids, cutoff, four cusp integrals and all signed error intervals.")
