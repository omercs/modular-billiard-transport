"""Use published sine–Bessel series to bound packet overlaps and full norms."""
import argparse
from fractions import Fraction as F
from functools import lru_cache

import initial_packet_weights as base
from flint import acb, arb, ctx, fmpq
from phase_packet_weights import FIRST, K, finish, template

RECORDS = "results_phase_packet/published_records.json"
PHASE = "results_phase_packet/first_eight.json"


def real(q):
    q = F(q)
    return arb(fmpq(q.numerator,q.denominator))


def around(c, e):
    assert F(e) >= 0
    return real(c) + arb(0,real(e).upper())


def witness(value):
    return list(map(str,base.bounds(value)))


@lru_cache(None)
def rule(order, precision):
    assert ctx.prec == precision
    return [arb.legendre_p_root(order,i,weight=True) for i in range(order)]


def nodes(start, stop, order):
    half, middle = (stop-start)/2,(stop+start)/2
    for x,w in rule(order,ctx.prec):
        yield real(middle)+real(half)*x, real(half)*w


def disc_error(length, order):
    # All panels have half-length/disc-radius <= 1/4. Compare quadrature
    # and integral to the same Taylor polynomial of degree 2*order-1.
    return real(2*length*10**12*F(1,4)**(2*order)/F(3,4))


def uniform_tail(n0, q):
    return q**n0/2*(n0/(1-q)+q/(1-q)**2)


def projected(row, order, bits, retained, detector=False, height=F(3,2)):
    if detector and height not in (F(3,2),F(7,4)):
        raise ValueError("Detector must coincide with a supported quadrature panel edge")
    ctx.prec=bits
    coeff = row["coeffs"][1:-1].split(",")
    err = row["errs"][1:-1].split(",")
    assert len(coeff)==len(err)==24 and F(coeff[0])==1 and F(err[0])==0
    a = [around(v,e) for v,e in zip(coeff[:retained],err[:retained])]
    assert all(abs(v)<(i+2)**2 for i,v in enumerate(a))
    assert row["symmetry"]==1
    r = around(row["r"],row["dr"])
    assert r>0
    nu = acb(0,r)
    twopi=2*arb.pi()

    def coefficients(y):
        arg=y*twopi
        return [v*acb(arg*n).bessel_k(nu).real for n,v in enumerate(a,1)]

    # Norm below y=1. Boundary parameter s satisfies y=sqrt(1-s²).
    # Integrate all products of horizontal sines analytically from s to 1/2.
    lower_norm=arb(0)
    for panel in range(4):
        for s,ws in nodes(F(panel,8),F(panel+1,8),order):
            y=(1-s*s).sqrt()
            c=coefficients(y)
            h=[arb(1)/2-s]+[-(2*l*s).sin_pi()/(twopi*l) for l in range(1,2*retained+1)]
            gram=arb(0)
            for n,v in enumerate(c,1):
                gram += v*v*(h[0]-h[2*n])/2
                for m in range(1,n):
                    gram += v*c[m-1]*(h[n-m]-h[n+m])
            lower_norm += ws*s/(y*y)*gram
    lower_norm += arb(0,disc_error(F(1,2),order))
    # Above y=1 the full-width sine Gram matrix is diagonal. The same
    # Bessel evaluations give both packet integrals for 1<=y<=2.
    upper_norm=arb(0)
    cap_norm=arb(0)
    plain, kicked=arb(0),acb(0)
    cap_plain,cap_kicked=arb(0),acb(0)
    xmom=[2*(1-(-1)**n)/(twopi*n)**3 for n in range(1,retained+1)]
    for scale in (1,2,4,8):
        for j in range(4):
            start,stop=F(scale*(4+j),4),F(scale*(5+j),4)
            for y,wy in nodes(start,stop,order):
                c=coefficients(y)
                norm_term = wy*sum(v*v for v in c)/(4*y)
                upper_norm += norm_term
                if detector and start>=height:
                    cap_norm += norm_term
                if scale==1:
                    horizontal=sum(v*t for v,t in zip(c,xmom))
                    integrand=arb(604800).sqrt()*(y-1)**2*(2-y)**2*horizontal/y.sqrt()
                    step_plain=wy*integrand
                    step_kicked=step_plain*acb(0,K*(y*2/3).log()).exp()
                    plain += step_plain
                    kicked += step_kicked
                    if detector and start>=height:
                        cap_plain += step_plain
                        cap_kicked += step_kicked
    upper_norm += arb(0,disc_error(F(15),order))
    quad = disc_error(F(1),order)
    plain += arb(0,quad)
    kicked += acb(arb(0,quad),arb(0,quad))
    # ||series - truncated series on y<=16|| <= uniform error since
    # area(D)=pi/6<1. The omitted cusp beyond 16 is bounded in full.
    missing=uniform_tail(retained+1,arb(-5).exp())+uniform_tail(1,arb(-96).exp())
    norm2=lower_norm+upper_norm
    assert norm2>0
    norm=norm2.sqrt()+arb(0,missing.upper())
    assert norm>0
    result=dict(label=row["maass_label"], r=[str(F(row["r"])-F(row["dr"])),
                                            str(F(row["r"])+F(row["dr"]))],
                norm_raw=witness(norm), truncation_norm_error_upper=str(base.bounds(missing)[1]))
    for key,value in (("plain",plain),("phase",kicked)):
        amplitude=(abs(value)+arb(0,missing.upper()))/norm
        lo,hi=base.bounds(amplitude)
        result[key]=base.display((max(F(0),lo)**2,min(F(1),hi)**2))
    if detector:
        cap_norm += arb(0,disc_error(16-height,order))
        assert cap_norm>0
        cap_fraction=(cap_norm.sqrt()+arb(0,missing.upper()))/norm
        result["cap_fraction"]=witness(cap_fraction**2)
        for key,value in (("plain",acb(plain)),("phase",kicked)):
            extra=arb(0,missing.upper())
            z=(value+acb(extra,extra))/norm
            result[key+"_signed"]=[witness(z.real),witness(z.imag) if key=="phase" else ["0","0"]]
        cap_error=missing.upper()+disc_error(2-height,order)
        for key,value in (("plain",acb(cap_plain)),("phase",cap_kicked)):
            z=(value+acb(arb(0,cap_error),arb(0,cap_error)))/norm
            result[key+"_cap"]=[witness(z.real),witness(z.imag) if key=="phase" else ["0","0"]]
    return result


def positive_overlap(a,b):
    return max(F(a[0]),F(b[0])) <= min(F(a[1]),F(b[1]))


def extension(low, rows, key, next_r):
    modes=[template(tuple(map(F,m["spatial_weight"])),level,dict(mode=m["mode"],spatial_weight=m["spatial_weight"]))
           for m,level in zip(low["modes"],base.load(base.COUNT)["eigenvalue_intervals"])]
    for m in rows:
        r=tuple(map(F,m["r"]))
        modes.append((tuple(map(F,m[key])),r,tuple(v*v for v in r),
                      dict(mode=m["odd_mode"],spatial_weight=m[key],label=m["label"])))
    summary=base.norm_budget(modes,next_r**2+F(1,4),F(low["mean_frequency_squared_exact"]),
                             F(low["mean_frequency_fourth_exact"]))
    for norm in ("spatial","conserved"):
        summary["first_block_"+norm]=summary.pop("first_eight_"+norm)
    summary["last_odd_mode"]=len(modes)
    return summary


def calculate():
    data=base.load(RECORDS)["rows"]
    assert [v["nspec"] for v in data]==list(range(11,33))
    assert all(v["maass_label"]==f'1.0.1.{v["nspec"]}.1' for v in data)
    assert all(F(x["r"])+F(x["dr"])<F(y["r"])-F(y["dr"]) for x,y in zip(data,data[1:]))
    assert all(v["symmetry"] in (0,1) for v in data)
    odds=[v for v in data if v["symmetry"]==1]
    assert odds[0]["nspec"]==11 and odds[1]["nspec"]==13
    original, phase=base.load(FIRST),base.load(PHASE)
    rows=[]
    for i,row in enumerate(odds[:-1],8):
        # Second independent grid, precision and truncation for the
        # local control and first newly imported form.
        result=projected(row,54,256,24)
        if i in (8,9):
            replay=projected(row,61,320,22)
            assert all(positive_overlap(result[k],replay[k]) for k in ("norm_raw","plain","phase"))
            result["different_grid_control"]={k:replay[k] for k in ("norm_raw","plain","phase")}
        if i==8:
            for key,low in (("plain",original),("phase",phase)):
                a,b=map(F,low["modes"][7]["spatial_weight"])
                l,h=map(F,result[key])
                assert a<l<=h<b
        result["odd_mode"]=i
        rows.append(result)
        print("published odd mode",i,result["plain"],result["phase"],flush=True)
    summaries={}
    for key,low in (("plain",original),("phase",phase)):
        checkpoints=[]
        for j in range(1,len(rows)):
            following=odds[j+1]
            cutoff=F(following["r"])-F(following["dr"])
            summary=extension(low,rows[1:j+1],key,cutoff)
            checkpoints.append({k:summary[k] for k in
                ("last_odd_mode","first_block_spatial","first_block_conserved","remaining_spatial","remaining_conserved")})
        summaries[key]=dict(final=summary,checkpoints=checkpoints)
    return dict(source_sha256=base.digest(RECORDS), first_packet_sha256=base.digest(FIRST),
                phase_packet_sha256=base.digest(PHASE),records=rows,
                last_record_for_frequency_floor=odds[-1]["maass_label"],summary=summaries)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    finish(calculate(),"published_extension.json",args.check)
