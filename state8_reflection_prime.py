"""Predict prime seven from three geometric Hecke intervals and odd modular reflection."""
import argparse
from fractions import Fraction as F
from math import isqrt

import initial_packet_weights as base
from flint import acb, arb, ctx
from height_current import symmetric
from height_current_spectrum import interval, out, write_or_check
from phase_published_modes import RECORDS, around, real

YS = (F(1),F(17,16),F(9,8))


def degree_bound(n):
    # Norm of the normalized Hecke correspondence.
    return sum(d+n//d if d*d!=n else d for d in range(1,isqrt(n)+1) if n%d==0)/real(n).sqrt()


def smooth_coeff(n, primes):
    value = arb(1)
    for p,ap in primes.items():
        prev,cur = arb(0),arb(1)
        while n%p==0:
            n //= p
            prev,cur = cur,ap*cur-prev
        value *= cur
    return value if n==1 else None


def kernel(x, r):
    # Shift the full-line Fourier integral by i*theta before bounding
    # the order derivative. This preserves its small size at low harmonics.
    m = r.mid()
    theta = arb.pi()/3
    u = x/2
    shifted = (-r.lower()*theta-u).exp()*(1/u+theta*(arb.pi()/(2*u)).sqrt())
    deriv = min(((-x).exp()/x).upper(),shifted.upper())
    return acb(x).bessel_k(acb(0,m)).real + symmetric((abs(r-m)*deriv).upper())


def tail(n,scale):
    # n |a_n| K_ir(2 pi n scale) <= n² exp(-2 pi n scale)/(2 sqrt(scale)).
    q = (-2*arb.pi()*scale).exp()
    return n*n*q**n/(2*scale.sqrt()*(1-q*real(F(n+1,n)**2)))


def predict(r,primes,y,cut):
    # y^(3/2) times the weighted sum of Bessel kernels is odd in log y.
    scale = real(y)
    known,unknown = arb(0),arb(0)
    for n in range(1,cut+1):
        def weight(s):
            return s*s.sqrt()*kernel(2*arb.pi()*n*s,r)
        w = n*(weight(scale)+weight(1/scale))
        if n==7:
            seven = w
            continue
        a = smooth_coeff(n,primes)
        if a is None:
            unknown += degree_bound(n)*abs(w)
        else:
            known += a*w
    far = sum(s*s.sqrt()*tail(cut+1,s) for s in (scale,1/scale))
    assert not seven.contains(0)
    predicted = (-known+symmetric((unknown+far).upper()))/seven
    return predicted, dict(prediction=out(predicted),
        unresolved_radius_in_a7=out((unknown+far)/abs(seven))[1],
        known_input_radius_in_a7=out(known.rad()/abs(seven))[1])


def geometry():
    source=base.load(base.COUNT)
    assert source["prime_order"]==[2,3,5]
    r=(interval(source["eigenvalue_intervals"][7])-real(F(1,4))).sqrt()
    primes={p:interval(a) for p,a in zip(source["prime_order"],source["coefficient_intervals"][7])}
    return r,primes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    ctx.prec=320
    r,primes=geometry()
    evidence={}
    for cut in (10,24):
        evidence[str(cut)]={}
        for y in YS:
            box,record=predict(r,primes,y,cut)
            evidence[str(cut)][str(y)]=record
    boxes=[interval(record["prediction"]) for record in evidence["24"].values()]
    common=boxes[0]
    for box in boxes[1:]:
        common=common.intersection(box)
    prediction=base.display((max(F(row["prediction"][0]) for row in evidence["24"].values()),
                             min(F(row["prediction"][1]) for row in evidence["24"].values())))
    # Only now access the external record and the hidden entry.
    reference=next(row for row in base.load(RECORDS)["rows"] if row["nspec"]==11)
    assert reference["symmetry"]==1 and reference["maass_label"]=="1.0.1.11.1"
    assert around(reference["r"],reference["dr"]).overlaps(r)
    a7=around(reference["coeffs"][1:-1].split(",")[6],reference["errs"][1:-1].split(",")[6])
    assert all(box.contains(a7) for box in boxes)
    assert common.contains(a7) and not common.overlaps(-a7)
    result=dict(state=8, geometry_sha256=base.digest(base.COUNT),tests=evidence,
        primary_before_other_heights=evidence["24"]["1"]["prediction"],intersection=prediction,
        held_out=out(a7),held_out_label=reference["maass_label"],reference_sha256=base.digest(RECORDS))
    write_or_check(base.ROOT/"results_eighth_height8"/"reflection_prime7.json",result,args.check)
    print("a7, primary / joint / external:", result["primary_before_other_heights"],prediction,out(a7))


if __name__=="__main__":
    main()
