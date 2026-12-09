"""Horizontal charge profiles and spectral-cutoff checks for the packets."""
import argparse
from fractions import Fraction as F

import initial_packet_weights as base
from flint import acb, acb_mat, arb, ctx
from height_current import apply, dot, root_upper, symmetric
from height_current_spectrum import DIR, interval, out, write_or_check
from packet_scattering import (DEST, PACKETS, TIMES, UPPER_DIR, amplitudes,
                               evolve, fourier, published)
from phase_published_modes import real, uniform_tail
from two_detector_balance import load_lines

HEIGHTS = [1+F(k,32) for k in range(65)]
CONTROL_HEIGHTS = [F(1),F(3,2),F(7,4),F(2),F(5,2),F(3)]


def resolved_trace_norm(field, column, omitted_bound, height):
    truncated = sum(abs(field[k,column])**2 for k in range(field.nrows()))/4
    return root_upper(truncated+omitted_bound**2/(2*height))


def profiles(control, modes=20, all_mode_checks=None):
    ctx.prec = (416 if control else 352) if modes == 40 else (320 if control else 256)
    harmonics = 22 if control else 24
    heights = CONTROL_HEIGHTS if control and modes == 20 else HEIGHTS
    traces = load_lines(UPPER_DIR, modes == 40, control)["modes"]
    raw = published()[:modes]
    assert len(traces) == modes
    assert [m["label"] for m in traces] == [m["maass_label"] for m in raw]
    coeffs = [fourier(row,harmonics) for row in raw]
    r = [interval(row["r"]) for row in traces]
    norms = [interval(row["norm_raw"]) for row in traces]
    phases, charge, fourier_sums = [], {}, {}
    checks = {}
    if all_mode_checks is not None:
        budgets = base.load(DIR/("current_higher_control.json" if control else "current_higher.json"))["remaining_moments"]
    density = {name:[] for name in PACKETS}
    for name in PACKETS:
        c = amplitudes(traces,name)
        charge[name] = sum(rr*abs(z)**2 for rr,z in zip(r,c))
        fourier_sums[name] = (sum(abs(z)/ni for z,ni in zip(c,norms)),
                              sum(rr*abs(z)/ni for rr,z,ni in zip(r,c,norms)))
        if all_mode_checks is not None:
            assert modes == 40
            m = budgets[PACKETS[name]]
            t0,m1,m2,m4 = [interval(m[k]) for k in ("remaining_spatial","remaining_frequency_first_moment",
                                       "remaining_frequency_second_moment","remaining_frequency_fourth_moment")]
            checks[name] = (root_upper(root_upper(t0*m2)), root_upper(root_upper(m2*m4)),
                            charge[name]+m1)
        for t in TIMES:
            v = evolve(c,r,t)
            phases.extend((v,[rr*z for rr,z in zip(r,v)]))
    propagator = acb_mat([list(row) for row in zip(*phases)])
    for h in heights:
        y = real(h)
        arg = 2*arb.pi()*y
        features = acb_mat([[coeffs[j][k-1]*acb(arg*k).bessel_k(acb(0,r[j])).real/norms[j]
                             for j in range(modes)] for k in range(1,harmonics+1)])
        field = features * propagator
        # Raw omitted sqrt(y) K series has sup <= sum n exp(-2 pi n y)/2.
        # Orthogonality removes the two mixed harmonic products.
        omitted = uniform_tail(harmonics+1,(-arg).exp())
        for idx,name in enumerate(PACKETS):
            fu,fv = fourier_sums[name]
            error = symmetric(omitted**2*(fu*fv)/(2*y))
            row = []
            for t_index in range(len(TIMES)):
                col = 2*(idx*len(TIMES)+t_index)
                value = sum((field[k,col].conjugate()*field[k,col+1]).real
                            for k in range(harmonics))/4
                finite = value+error
                row.append(out(finite/charge[name]))
                exact_zero = t_index == 0 and (h == 1 or h >= 2)
                if all_mode_checks is not None and (F(row[-1][0]) <= 0 or exact_zero):
                    # Field and velocity traces after division by sqrt(y).
                    tail_u,tail_v,norm = checks[name]
                    lu = resolved_trace_norm(field,col,omitted*fu,y)
                    lv = resolved_trace_norm(field,col+1,omitted*fv,y)
                    full = (finite+symmetric(lu*tail_v+lv*tail_u+tail_u*tail_v))/norm
                    if exact_zero:
                        assert full.contains(0), (name,h,full)
                        full = arb(0)
                    all_mode_checks[(name,str(h),str(TIMES[t_index]))] = out(full)
            density[name].append(row)
    return density


def strip_check(profiles, modes=20):
    """Compare the plotted density with the archived direct spatial integral."""
    from two_detector_strip import DEST as strip_folder
    rows = load_lines(UPPER_DIR, modes == 40, False)["modes"]
    triangle = base.load(strip_folder/"strip.json")["gram_lower"]
    matrix = [[interval(triangle[max(i,j)][min(i,j)]) for j in range(modes)] for i in range(modes)]
    r = [interval(row["r"]) for row in rows]
    largest = {4:F(0), 8:F(0)}
    for name in PACKETS:
        c = amplitudes(rows,name)
        norm = sum(rr*abs(z)**2 for rr,z in zip(r,c))
        for j,t in enumerate(TIMES):
            v = evolve(c,r,t)
            exact = dot(v,apply(matrix,[rr*z for rr,z in zip(r,v)])).real/norm
            for panels in largest:
                step = F(1,4*panels)
                quad = arb(0)
                for k in range(panels+1):
                    h = F(3,2)+k*step
                    q = interval(profiles[name][HEIGHTS.index(h)][j])
                    weight = 1 if k in (0,panels) else (4 if k%2 else 2)
                    quad += weight*q/real(h)
                err = abs(quad*real(step/3)-exact)
                largest[panels] = max(largest[panels],base.bounds(err)[1])
    return {str(n):base.display((F(0),e))[1] for n,e in largest.items()}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = profiles(False)
    holdout = profiles(True)
    for name in PACKETS:
        for i,y in enumerate(CONTROL_HEIGHTS):
            for a,b in zip(data[name][HEIGHTS.index(y)], holdout[name][i]):
                assert max(F(a[0]),F(b[0])) <= min(F(a[1]),F(b[1])),(name,y,a,b)
    result = dict(heights=list(map(str,HEIGHTS)), times=list(map(str,TIMES)),
                  control_heights=list(map(str,CONTROL_HEIGHTS)), density_per_log_y=data,
                  strip_simpson_max_abs_discrepancy=strip_check(data),
                  definition="Projected signed charge per log(y), divided by the packet's own 20-mode charge.")
    if not args.check:
        DEST.mkdir(exist_ok=True)
    write_or_check(DEST/"height_profiles.json",result,args.check)
    print("Reproduced the twenty-mode profiles and checked all six holdout heights.")
