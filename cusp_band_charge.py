"""Enclose the signed away-packet charge in a fixed bin using forty audited modes."""
import argparse
from fractions import Fraction as F

import initial_packet_weights as base
from flint import acb, arb, arb_mat, ctx
from height_current import apply, dot, region_charge, region_residual, root_upper, symmetric
from height_current_spectrum import DIR, interval, out, write_or_check
from packet_scattering import DEST, UPPER_DIR, amplitudes, evolve, fourier, published
from phase_published_modes import nodes, real
from two_detector_balance import load_lines

LOW, HIGH, TIME = F(91,64), F(93,64), F(13,16)


def strip_matrix(rows, order, harmonics, panels):
    records = published()[:len(rows)]
    assert [s["maass_label"] for s in records] == [s["label"] for s in rows]
    step = (HIGH-LOW)/panels
    grid = [(y,w) for i in range(panels) for y,w in nodes(LOW+i*step,LOW+(i+1)*step,order)]
    ratios = real(step/2) / real(F(1,4))
    # Raw analytic Gram integrand has modulus below one on each radius-1/4 disc.
    gauss = 2*real(HIGH-LOW)*ratios**(2*order)/(1-ratios)
    # On the real interval: n^3 * K_i K_j/(4y) <= n^2 exp(-4 pi n LOW).
    q = (-4*arb.pi()*real(LOW)).exp()
    h = harmonics+1
    omitted = real(HIGH-LOW)*h*h*q**h/(1-4*q)
    values, norms = [], [interval(row["norm_raw"]) for row in rows]
    for row, rec, norm in zip(rows,records,norms):
        nu = acb(0,interval(row["r"]))
        coefficients = fourier(rec,harmonics)
        vector = []
        for y,w in grid:
            scale = (w/(4*y)).sqrt()/norm
            vector.extend(scale*a*acb(2*arb.pi()*n*y).bessel_k(nu).real
                          for n,a in enumerate(coefficients,1))
        values.append(vector)
    V = arb_mat(values)
    B = V*V.transpose()
    return [[B[i,j]+symmetric(((gauss+omitted)/(ni*nj)).upper())
             for j,nj in enumerate(norms)] for i,ni in enumerate(norms)]


def region_norm(B, v):
    return root_upper(dot(v,apply(B,v)).real)


def bounds(control):
    bits,order,nh,panels = (384,33,22,2) if control else (320,36,24,1)
    ctx.prec = bits
    rows = load_lines(UPPER_DIR,True,control)["modes"]
    assert len(rows) == 40
    B = strip_matrix(rows,order,nh,panels)
    r = [interval(row["r"]) for row in rows]
    c = amplitudes(rows,"away")
    v = evolve(c,r,TIME)
    rv = [a*b for a,b in zip(r,v)]
    n40 = sum(a*abs(b)**2 for a,b in zip(r,c))
    suffix = "_control" if control else ""
    data = base.load(DIR/f"current_higher{suffix}.json")["remaining_moments"]["phase"]
    T,M1,M2,M4 = [interval(data[k]) for k in ("remaining_spatial","remaining_frequency_first_moment",
            "remaining_frequency_second_moment","remaining_frequency_fourth_moment")]
    norm = n40+M1
    width = real(HIGH/LOW).log()
    def localized(mass, derivative):
        return min(root_upper(mass),root_upper(width*root_upper(mass*derivative)))
    a = localized(T,M2)
    low = dot(v,apply(B,rv)).real
    basic = low + symmetric(region_norm(B,v)*localized(M2,M4)
                  + region_norm(B,rv)*a + a*localized(M2,M4))
    full = basic
    winners = {}
    # Fixed grid of valid carrier inequalities; their intersection remains valid.
    for carrier in range(0,81,2):
        s = real(carrier)
        var = M2-2*s*M1+s*s*T
        # M3 >= M2^2/M1 by moment log-convexity.
        var_deriv = M4-2*s*M2**2/M1+s*s*M2
        b = localized(var.upper(),var_deriv.upper())
        mix = [z+s*w for z,w in zip(rv,v)]
        cross1 = min(root_upper(T)*region_residual(B,mix),a*region_norm(B,mix))
        cross2 = min(root_upper(var)*region_residual(B,v),b*region_norm(B,v))
        self_tail = (M1+symmetric(root_upper(T*M2)))/2
        self_tail = self_tail.intersection(arb(0).union((s*a*a).upper())+symmetric(a*b))
        enclosure = low+self_tail+symmetric(cross1+cross2)
        if enclosure.upper() < full.upper():
            winners["upper_carrier"] = carrier
        if enclosure.lower() > full.lower():
            winners["lower_carrier"] = carrier
        full = full.intersection(enclosure)
    _, old = region_charge(B,v,rv,arb(46),root_upper(M2-92*M1+46**2*T),T,M1,M2)
    full = full.intersection(old)
    return dict(bits=bits,order=order,harmonics=nh,panels=panels,projected=out(low/n40),
                low_with_full_denominator=out(low/norm),full=out(full/norm),basic=out(basic/norm),
                regional_control=out(old/norm),**winners)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args = p.parse_args()
    runs = [bounds(control) for control in (False,True)]
    def common(key):
        a,b = [v[key] for v in runs]
        lo=max(map(F,(a[0],b[0]))); hi=min(map(F,(a[1],b[1])))
        return base.display((lo,hi))
    inputs=[base.COUNT, "cusp_band_prime_protocol.txt",
            "results_height_current/published_low_records.json","results_phase_packet/published_records.json",
            "results_height_current/published_high_records.json"]
    for suffix in ("","_control"):
        inputs.extend([DIR/f"current_higher{suffix}.json",UPPER_DIR/f"traces{suffix}.json",UPPER_DIR/f"traces_higher{suffix}.json"])
    result=dict(time=str(TIME),band=[str(LOW),str(HIGH)],packet="away",grids=runs,
                projected=common("projected"),full=common("full"),
                inputs={str((base.ROOT/k).relative_to(base.ROOT)):base.digest(k) for k in inputs})
    write_or_check(DEST/"narrow_band_charge.json",result,args.check)
    print("40-mode and all-spectrum fractions:",result["projected"],result["full"])


if __name__=="__main__":
    main()
