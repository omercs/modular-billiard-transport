"""Predict and separately validate the state-eight quadratic twist of conductor nine."""
import argparse
from fractions import Fraction as F
from math import factorial

import initial_packet_weights as base
from flint import acb, arb, ctx
from height_current import symmetric
from height_current_spectrum import interval, write_or_check
from phase_published_modes import nodes, real
from state8_reflection_prime import degree_bound, geometry, kernel, smooth_coeff

OUT = base.ROOT / "results_eighth_height8"
FORECAST = OUT / "twist3_forecast.json"
CHECKS = OUT / "twist3_holdout.json"
PROTOCOL = "state8_twist3_protocol.txt"
SCHEMES = ((320,24,4,36),(384,36,6,32))
END = 40


def chi(n):
    return (0, 1, -1)[n % 3]


def box(x):
    a,b = base.bounds(x)
    return [base.outward_decimal(a,40), base.outward_decimal(b,40,upper=True)]


def joint(boxes):
    lo = max(F(item[0]) for item in boxes)
    hi = min(F(item[1]) for item in boxes)
    assert lo <= hi
    return [base.outward_decimal(lo,40), base.outward_decimal(hi,40,upper=True)]


def integrated_tail(start, first):
    """Bound the raw Mellin integral on u>=start, summed for n>=first."""
    a = real(start)
    k = 2*arb.pi()*first/3
    poly = sum(factorial(3)//factorial(3-j)*a**(3-j)/k**(j+1) for j in range(4))
    ratio = real(F(first+1,first))*(-2*arb.pi()*a/3).exp()
    assert ratio < 1
    return arb(3).sqrt()/2*first*poly*(-k*a).exp()/(1-ratio)


def trace_tail(u, first):
    q = (-2*arb.pi()*u/3).exp()
    return arb(3).sqrt()/2*first*q**first/(1-q*real(F(first+1,first)))


def trace(u, r, coefficients):
    """Direct Fourier sum, with no use of inversion in this routine."""
    u = real(u)
    value = sum(chi(n)*coeff*u.sqrt()*kernel(2*arb.pi()*n*u/3,r)
                for n,coeff in enumerate(coefficients,1) if chi(n))
    err = trace_tail(u,len(coefficients)+1)
    return value+symmetric(err.upper()),err


def mellin_weights(r,cut,panels,order):
    # Wd multiplies a_n in Lambda'(1/2)/8; W4 in Lambda(4)/4.
    weights = [[arb(0),arb(0)] for _ in range(cut)]
    for i in range((END-1)*panels):
        left = 1+F(i,panels)
        for u,w in nodes(left,left+F(1,panels),order):
            wd = w*u.log()/u.sqrt()
            w4 = w*(u**3-1/u**4)
            arg = 2*arb.pi()*u/3
            for n in range(1,cut+1):
                if chi(n):
                    k = kernel(n*arg,r)
                    weights[n-1][0] += wd*k
                    weights[n-1][1] += w4*k
    return weights


def coefficients(primes,cut):
    items = []
    for n in range(1,cut+1):
        value = smooth_coeff(n,primes)
        items.append(value if value is not None else symmetric(degree_bound(n).upper()))
    return items


def scheme(bits,cut,panels,order):
    ctx.prec=bits
    r,base_primes=geometry()
    extended = {**base_primes, 7:interval(base.load(OUT/"reflection_prime7.json")["intersection"]),
                11:interval(base.load(OUT/"reflection_prime11_heights.json")["intersection"])}
    weights=mellin_weights(r,cut,panels,order)
    # On radius-1/2 discs, Re u>1/2, |u|<41 and |K_ir(2 pi n u/3)|<2.
    # Thus both raw integrands are bounded by 200000, independently of r,n.
    q=real(F(1,panels))
    quad=2*(END-1)*200000*q**(2*order)/(1-q)*sum(degree_bound(n) for n in range(1,cut+1) if chi(n))
    far_u,far_n=integrated_tail(END,1),integrated_tail(1,cut+1)
    error=symmetric((quad+far_u+far_n).upper())
    gamma0=(3/arb.pi()).sqrt()*abs(acb(real(F(1,4)),r/2).gamma())**2
    gamma4=(3/arb.pi())**4*abs(acb(2,r/2).gamma())**2
    results={}
    for label,primes in (("geometry_only",base_primes),("with_predicted_7_11",extended)):
        a=coefficients(primes,cut)
        trace_value,err=trace(F(5,4),r,a)
        accum=[sum(chi(n)*c*weights[n-1][j] for n,c in enumerate(a,1) if chi(n)) for j in (0,1)]
        slope=8*(accum[0]+error)/gamma0
        value4=4*(accum[1]+error)/gamma4
        results[label]=dict(predicted_h_at_4_over_5=box(-trace_value),
                            opposite_sign=box(trace_value),ordinary_slope=box(slope),ordinary_L4=box(value4),
                            slope_radius_retained_unknown_upper=box(8*sum(degree_bound(n)*abs(weights[n-1][0])
                                for n in range(1,cut+1) if chi(n) and smooth_coeff(n,primes) is None)/gamma0)[1])
    return dict(bits=bits,cut=cut,panels_per_unit=panels,gauss_order=order,outcomes=results,
                raw_quadrature_error_upper=box(quad)[1],raw_u_tail_upper=box(far_u)[1],
                raw_n_tail_upper=box(far_n)[1],direct_trace_tail_upper=box(err)[1],
                slope_radius_from_n_tail_upper=box(8*far_n/gamma0)[1],
                slope_radius_from_u_tail_upper=box(8*far_u/gamma0)[1],
                slope_radius_from_quadrature_upper=box(8*quad/gamma0)[1])


def forecast():
    runs=[]
    for args in SCHEMES:
        print("Twist quadrature",args,flush=True)
        runs.append(scheme(*args))
    final={label:{key:joint([run["outcomes"][label][key] for run in runs])
                  for key in ("predicted_h_at_4_over_5","opposite_sign","ordinary_slope","ordinary_L4")}
           for label in runs[0]["outcomes"]}
    return dict(character="Kronecker(-3/n)",conductor=9,parity=0,root=-1,
                normalization="(3/pi)^s Gamma((s+ir)/2) Gamma((s-ir)/2) L_chi(s)",
                runs=runs,intersection=final,source_sha256={str((base.ROOT/f).relative_to(base.ROOT)):base.digest(f)
                     for f in (PROTOCOL,base.COUNT,OUT/"reflection_prime7.json",OUT/"reflection_prime11_heights.json")})


def validate(saved):
    from phase_published_modes import RECORDS, around
    ctx.prec=384
    row=next(row for row in base.load(RECORDS)["rows"] if row["maass_label"]=="1.0.1.11.1")
    assert row["symmetry"]==1
    r=around(row["r"],row["dr"])
    assert r.overlaps(geometry()[0])
    cs=row["coeffs"].strip("{}").split(",")
    es=row["errs"].strip("{}").split(",")
    assert len(cs)>=24 and len(es)>=24
    a=[around(c,e) for c,e in zip(cs[:24],es[:24])]
    u=real(F(4,5))
    # Sum on the reserved side directly. Use interval-order Bessel evaluations
    # on the independent, much tighter published spectral interval.
    finite=sum(chi(n)*c*u.sqrt()*acb(2*arb.pi()*n*u/3).bessel_k(acb(0,r)).real
               for n,c in enumerate(a,1) if chi(n))
    omitted=trace_tail(u,25)
    direct=finite+symmetric(omitted.upper())
    primes={p:a[p-1] for p in (2,3,5,7,11,13,17,19,23)}
    count=512
    direct4=sum(chi(n)*c/n**4 for n,c in enumerate(coefficients(primes,count),1) if chi(n))
    d_tail=real(F(2,3))/real(count)**real(F(3,2))
    direct4+=symmetric(d_tail.upper())
    def overlap(left,right):
        return max(F(left[0]),F(right[0]))<=min(F(left[1]),F(right[1]))
    checks={}
    for label,item in saved["intersection"].items():
        checks[label]=dict(predicted_overlaps_direct=overlap(item["predicted_h_at_4_over_5"],box(direct)),
                wrong_sign_disjoint=not overlap(item["opposite_sign"],box(direct)),
                L4_agrees=overlap(item["ordinary_L4"],box(direct4)))
    return dict(forecast_sha256=base.digest(FORECAST),reference_sha256=base.digest(RECORDS),
                label=row["maass_label"],direct_h_at_4_over_5=box(direct),reference_trace_tail_upper=box(omitted)[1],
                direct_L4=box(direct4),dirichlet_tail_upper=box(d_tail)[1],dirichlet_cut=count,checks=checks)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("forecast","validate"))
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    if args.stage=="forecast":
        result=forecast()
        write_or_check(FORECAST,result,args.check)
        print(result["intersection"])
    else:
        result=validate(base.load(FORECAST))
        write_or_check(CHECKS,result,args.check)
        print(result)
