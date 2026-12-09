"""Ideal binary measurements in the positive-frequency modular billiard."""
import argparse
from fractions import Fraction as F

import initial_packet_weights as base
from flint import acb, arb, ctx
from check_height_current import intersection
from height_current import Detector, apply, dot, length2, root_upper, symmetric
from height_current_spectrum import HIGH, LOW, interval, out, write_or_check
from packet_scattering import DEST, PACKETS, UPPER_DIR, amplitudes, evolve, fourier, published
from phase_published_modes import RECORDS, real
from two_detector_balance import load_lines

TIME = F(1,2)
PRIME_CERT = DEST/"three_prime_certificate.json"


def two_mode_test(records):
    geometry = base.load(base.COUNT)
    levels = [interval(v) for v in geometry["eigenvalue_intervals"][:2]]
    frequencies = [(v-arb(1)/4).sqrt() for v in levels]
    a2 = [interval(v[0]) for v in geometry["coefficient_intervals"][:2]]
    assert geometry["prime_order"][0] == 2 and a2[0]<0<a2[1]
    for r,h,record in zip(frequencies,a2,records):
        assert r.overlaps(real(record["r"])+symmetric(real(record["dr"])))
        assert h.overlaps(fourier(record,2)[1])
    gap = frequencies[1]-frequencies[0]
    assert gap>0
    fair = arb.pi()/(2*gap)
    lo,hi = base.bounds(fair)
    tick = round(lo*10**6)
    assert tick==round(hi*10**6)
    setting = F(tick,10**6)
    checks = {}
    for key,t in (("start",arb(0)),("fair",fair),("first_swap",2*fair),("recovery",4*fair),
                  ("rounded_setting",real(setting))):
        v = [acb(0,r*t).exp()/arb(2).sqrt() for r in frequencies]
        plus,minus = v[0]+v[1],v[0]-v[1]
        p0 = (plus.conjugate()*plus).real/2
        p1 = (minus.conjugate()*minus).real/2
        formula = (1+(gap*t).cos())/2
        assert (p0+p1).contains(1) and p0.overlaps(formula) and p1.overlaps(1-formula)
        assert (abs(v[0])**2).contains(real(F(1,2))) and (abs(v[1])**2).contains(real(F(1,2)))
        if key!="rounded_setting":
            assert p0.contains(real(dict(start=1,fair=F(1,2),first_swap=0,recovery=1)[key]))
        checks[key] = dict(time=out(t),port_A=intersection(out(p0),out(formula),["0","1"]),
                           port_B=intersection(out(p1),out(1-formula),["0","1"]))
    return dict(frequencies=list(map(out,frequencies)),a2=list(map(out,a2)),
                gap=out(gap),fair_time=out(fair),rounded_setting=str(setting),
                direct_hecke_probabilities=["1/2","1/2"],recombination=checks)


def cap_click(det,l,theta):
    """Probability for a cap projector, including mixed and high-mode charge weights."""
    q = dot(l,apply(det.b,l)).real
    tail_mix = 2*root_upper(theta*(1-theta))*det.cap_residual(l)
    cap = (1-theta)*q+symmetric(tail_mix)+arb(0).union(theta.upper())
    return intersection(out(cap),out(q+symmetric(root_upper(theta))),["0","1"])


def packet_test():
    cert = base.load(PRIME_CERT)
    sources = published()
    result = {name:[] for name in PACKETS}
    for n in (20,40):
        positive_indices = []
        for i,row in enumerate(sources[:n]):
            a2 = fourier(row,2)[1]
            assert a2>0 or a2<0
            if a2>0:
                positive_indices.append(i)
        for control in (False,True):
            grid = "control" if control else "primary"
            det = Detector(load_lines(UPPER_DIR,n==40,control))
            assert [r["label"] for r in det.rows]==[r["maass_label"] for r in sources[:n]]
            for name in PACKETS:
                c = amplitudes(det.rows,name)
                v = [r.sqrt()*z for r,z in zip(det.r,evolve(c,det.r,TIME))]
                norm = length2(v).sqrt()
                assert norm>0
                l = [z/norm for z in v]
                theta = interval(cert["grid_witnesses"][str(n)][grid][name]["omitted_charge"])
                assert 0<theta and theta<1
                # The sign-of-T2 readout is diagonal, so it has no low/high cross term.
                p_plus = sum(abs(l[j])**2 for j in positive_indices)
                hecke = (1-theta)*p_plus+arb(0).union(theta.upper())
                result[name].append(dict(cutoff=n,grid=grid,
                                cap=cap_click(det,l,theta),
                                hecke=intersection(out(hecke),["0","1"])))
    final = {name:{k:intersection(*(v[k] for v in rows)) for k in ("cap","hecke")}
             for name,rows in result.items()}
    assert final["toward"]["hecke"]==final["away"]["hecke"] or (
        interval(final["toward"]["hecke"]).overlaps(interval(final["away"]["hecke"])))
    return dict(time=str(TIME),height="7/4",full_probabilities=final,checks=result)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable verification assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    ctx.prec=256
    data=dict(modal=two_mode_test(published()[:2]),packets=packet_test())
    files=[base.COUNT,PRIME_CERT,LOW,RECORDS,HIGH,*sorted(UPPER_DIR.glob("traces*.json"))]
    data["inputs"]={str((base.ROOT/f).relative_to(base.ROOT)):base.digest(f) for f in files}
    write_or_check(DEST/"binary_readout.json",data,args.check)
    print("Balanced time", data["modal"]["fair_time"])
    print("Fixed-time holdout", data["modal"]["recombination"]["rounded_setting"])
    print("Packet probabilities",data["packets"]["full_probabilities"])
