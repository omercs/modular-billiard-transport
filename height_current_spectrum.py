"""Prepare signed packet overlaps and normalized traces at the fixed detector."""
import argparse
import json
from fractions import Fraction as F

import initial_packet_weights as base
from flint import acb, arb, ctx
from phase_published_modes import RECORDS, around, projected, real

DIR = base.ROOT/"results_height_current"
LOW = "results_height_current/published_low_records.json"
HIGH = "results_height_current/published_high_records.json"
EXT = "results_phase_packet/published_extension.json"
H = F(3,2)


def interval(pair):
    return real(pair[0]).union(real(pair[1]))


def out(ball):
    return base.display(base.bounds(ball))


def write_or_check(path, result, check):
    if check:
        assert json.loads(path.read_text()) == result, path
    else:
        path.write_text(json.dumps(result,indent=2)+"\n")


def normalized_trace(row,r,n,norm,height):
    """Enclose values, vertical derivatives and omitted horizontal harmonics."""
    if not H <= height <= F(7,4):
        raise ValueError("Line trace tail bound requires 3/2 ≤ height ≤ 7/4")
    nu=acb(0,r)
    y=real(height)
    coeff=row["coeffs"][1:-1].split(",")
    err=row["errs"][1:-1].split(",")
    u,dy=[],[]
    for l in range(1,n+1):
        a=around(coeff[l-1],err[l-1])
        z=acb(2*arb.pi()*l*y)
        k=z.bessel_k(nu).real
        dk=-(z.bessel_k(nu-1)+z.bessel_k(nu+1)).real/2
        u.append(out(a*y.sqrt()*k/norm))
        dy.append(out(a*(k/(2*y.sqrt())+y.sqrt()*2*arb.pi()*l*dk)/norm))
    # For the missing horizontal harmonics cosh(t)<=exp(t²/2)
    # bounds |K'| by exp(-z) sqrt(pi/(2(z-1))) for positive z>1.
    # Throughout [3/2,7/4] both tails fit 2 n² exp(-9n), 20 n³ exp(-9n).
    q=arb(-9).exp()
    rem=real(1)/norm*q**(n+1)/(1-8*q)
    eps0=2*(n+1)**2*rem
    eps1=20*(n+1)**3*rem
    return u,dy,out(eps0)[1],out(eps1)[1]


def spectrum(control=False,higher=False,height=H):
    raw=base.load(LOW)["rows"]+base.load(RECORDS)["rows"]
    assert [v["nspec"] for v in raw]==list(range(1,33))
    records=[v for v in raw if v["symmetry"]==1][:-1]
    assert len(records)==20 and records[-1]["nspec"]==31
    old=base.load(EXT)["summary"]
    order,bits,n=(61,320,22) if control else (54,256,24)
    begin=1
    if higher:
        raw+=base.load(HIGH)["rows"]
        assert [v["nspec"] for v in raw]==list(range(1,76))
        assert all(v["maass_label"]==f'1.0.1.{v["nspec"]}.1' and v["symmetry"] in (0,1) for v in raw)
        assert all(F(x["r"])+F(x["dr"]) < F(y["r"])-F(y["dr"]) for x,y in zip(raw,raw[1:]))
        odd=[v for v in raw if v["symmetry"]==1]
        records=odd[20:40]
        floor=F(odd[40]["r"])-F(odd[40]["dr"])
        assert len(records)==20 and records[0]["nspec"]==32
        order,bits,n=(79,416,22) if control else (72,352,24)
        begin=21
    modes=[]
    for j,row in enumerate(records,begin):
        p=projected(row,order,bits,n,detector=True,height=height)
        if not higher:
            for key in ("plain","phase"):
                w=old[key]["final"]["modes"][j-1]["spatial_weight"]
                assert interval(p[key]).overlaps(interval(w))
        r=around(row["r"],row["dr"])
        u,dy,eps0,eps1=normalized_trace(row,r,n,interval(p["norm_raw"]),height)
        modes.append(dict(mode=j,label=row["maass_label"],r=p["r"],u=u,dy=dy,
                          plain=[out(interval(v)) for v in p["plain_signed"]],
                          phase=[out(interval(v)) for v in p["phase_signed"]],
                          plain_cap=[out(interval(v)) for v in p["plain_cap"]],
                          phase_cap=[out(interval(v)) for v in p["phase_cap"]],
                          cap=out(interval(p["cap_fraction"])),
                          u_tail_sup=eps0,dy_tail_sup=eps1))
        if height!=H:
            modes[-1]["norm_raw"]=p["norm_raw"]
    files=[LOW,RECORDS,EXT,"height_current_protocol.txt"]
    if higher:
        files.extend([HIGH,"results_height_current/refinement_protocol.txt"])
    if height!=H:
        files.append("two_detector_protocol.txt")
    result=dict(height=str(height),order=order,bits=bits,retained=n,modes=modes,
                inputs={k:base.digest(k) for k in files})
    if higher:
        result["next_r_lower"]=str(floor)
    return result


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--control",action="store_true")
    parser.add_argument("--higher",action="store_true")
    parser.add_argument("--second",action="store_true",help="prepare the upper detector at y=7/4")
    args=parser.parse_args()
    folder=base.ROOT/"results_two_detector" if args.second else DIR
    if not args.check:
        folder.mkdir(exist_ok=True)
    path=folder/("traces"+("_higher" if args.higher else "")+("_control" if args.control else "")+".json")
    write_or_check(path,spectrum(args.control,args.higher,F(7,4) if args.second else H),args.check)
    print(path.name,"verified")
