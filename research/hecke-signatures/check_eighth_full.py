"""Audit the height-7 partition, certify a_2, then run holdouts for state eight."""
import argparse
import copy
from fractions import Fraction as F
from itertools import combinations

import numpy as np
from numpy.polynomial.legendre import legval2d
from scipy.special import roots_legendre

from certify_quasimode import arb, ctx, fmpq, fmpq_mpoly_ctx, polynomial, qtext
from flint import acb
from certify_inversion import coords
from certify_odd_prime import digest, height, save
from check_odd_prime import audit_interfaces, boundary, coordinates, edges, rational, read
from check_seventh_full import band
from eighth_full_prime import CANDIDATE, INPUT, OUT, PIN, STATE_INDEX, power_rows
from maass_experiment import pullback
from odd_prime_cover import at
from seventh_full_prime import check_cover, geometry


def overlap(a, b):
    return max(a[0], b[0]) <= min(a[1], b[1])


def geometry_audit():
    assert digest(CANDIDATE) == PIN
    patches = geometry()
    segments = audit_interfaces(patches)
    assert len(patches) == 9 and segments == 7
    vertices = []
    cap_checks = []
    for term in ('up', 0, 1):
        cells = [p for p in patches if p['term'] == term]
        cuts = sorted({F(s) for p in cells for s in p['x']})
        for x in cuts:
            active = [p for p in cells if F(p['x'][0]) <= x <= F(p['x'][1])]
            levels = sorted({at(edge, x) for p in active for edge in edges(p)})
            for q in levels:
                meeting = [p for p in active if at(edges(p)[0], x) <= q <= at(edges(p)[1], x)]
                assert meeting
                for a, b in combinations(meeting, 2):
                    (point_a, wall_a), (point_b, wall_b) = boundary(a, x, q), boundary(b, x, q)
                    assert point_a == point_b or (wall_a and wall_b)
                vertices.append(dict(term=term, x=str(x), q=str(q), cells=[p['name'] for p in meeting]))
        for p in cells:
            a, b, c, d = p['matrix']
            assert a*d-b*c == 2
            if term == 'up':
                assert c == 0 and d*d == 1 and edges(p)[1] == (1, 0, F(49,4))
                bound = 'target height equals 2y, with exact last supported y=7/2'
            elif c == 0:
                assert d*d == 4
                bound = 'target height equals y/2 <= 7/2'
            else:
                assert c*c >= 1 and F(16,3) < 49
                bound = 'target height <= 2/y <= 4/sqrt(3) < 7'
            cap_checks.append(dict(name=p['name'], rule=bound))

    # The power rows used inside Acb must equal the full rational wavefunction,
    # coefficient by coefficient, including wall factors and the double cutoff.
    data = read(CANDIDATE)
    u, _, _, cap = polynomial(data, STATE_INDEX)
    pc = fmpq_mpoly_ctx.get(('x', 'y'), 'lex')
    x, y = pc.gens()
    bottom = qtext(data['y_basis_bottom'])
    scaled_x, scaled_y = 4*x-1, (2*y-cap-bottom)/(cap-bottom)
    interior = pc.constant(0)
    for row in reversed(power_rows(data)):
        poly_y = pc.constant(0)
        for coefficient in reversed(row.coeffs()):
            poly_y = poly_y*scaled_y + coefficient
        interior = interior*scaled_x + poly_y
    assert cap == 7 and u == x*(fmpq(1,2)-x)*(x*x+y*y-1)*(cap-y)**2*interior
    # Guard analytic callbacks at a square-root cut and a modular-map pole.
    assert not height((fmpq(0), fmpq(0), fmpq(1)), acb(2)).is_finite()
    assert all(not v.is_finite() for v in coords((0,-2,1,0), acb(0,1), acb(1)))

    controls = []
    def reject(label, bad):
        try:
            check_cover(bad)
        except ValueError:
            controls.append(label)
        else:
            raise AssertionError('Invalid cover accepted: '+label)

    for i, p in enumerate(patches):
        reject('omit '+p['name'], patches[:i]+patches[i+1:])
        reject('duplicate '+p['name'], patches+[p])
        bad = copy.deepcopy(patches)
        bad[i]['sign'] *= -1
        reject('flip '+p['name'], bad)
    for key, value in [('high', ['1','0','49']), ('matrix', [2,1,0,1])]:
        bad = copy.deepcopy(patches)
        bad[0][key] = value
        reject('upward '+key, bad)
    bad = copy.deepcopy(patches)
    bad[-1]['high'] = ['1','0','25']
    reject('downward cap at old height', bad)

    return dict(candidate_hash=PIN, patches=patches, common_segments=segments, vertices=vertices,
                cutoff_checks=cap_checks, controls_rejected=controls,
                source_wall_checks=['x=0','x=1/2','q=1','u and du/dy at y=7'],
                power_basis_equals_original_polynomial=True, analytic_cut_and_pole_rejected=True)


def certify():
    OUT.mkdir(exist_ok=True)
    coverage = geometry_audit()
    save(OUT/'coverage.json', coverage)
    patches = coverage['patches']
    runs = []
    witness = read(INPUT/'witness.json')
    for order, bits, tiles in [('x',256,1), ('t',384,2)]:
        directory = OUT/order
        config_path = directory/'config.json'
        config = read(config_path)
        assert config['patches'] == patches and config['candidate_hash'] == PIN
        assert (config['state'],config['index'],config['bits'],config['x_tiles'],config['order']) == (8,7,bits,tiles,order)
        assert all(digest(name) == h for name, h in config['sources'].items())
        result = read(directory/'expectation.json')
        assert result['config'] == digest(config_path) and result['witness_hash'] == digest(INPUT/'witness.json')
        assert result['prediction_hash'] == witness['counted_from'] == digest(INPUT/'prediction.json')
        records = []
        for i, patch in enumerate(patches):
            path = directory/f'patch_{i}.json'
            record = read(path)
            assert digest(path) == result['patch_hashes'][i] and record['config'] == result['config']
            assert (record['patch'],record['order'],record['bits'],record['x_tiles']) == (patch,order,bits,tiles)
            lo, hi = [rational(record[k]) for k in ('lower','upper')]
            assert lo <= hi
            records.append((lo,hi))
        assert len(result['patch_hashes']) == len(records) == 9
        for i, j in [(0,5),(1,8),(3,7)]:
            assert overlap(records[i], records[j])
        exp = tuple(map(rational,result['expectation']))
        norm = tuple(map(rational,result['norm']))
        assert 0 < norm[0] <= norm[1] and 0 < exp[0] < exp[1]
        # Independently verify inclusion of the raw sum divided by sqrt(2)*N
        # for this positive numerator, with only rational products and squares.
        lo, hi = (sum(v[j] for v in records) for j in (0,1))
        assert lo > 0 and 2*(exp[0]*norm[1])**2 <= lo**2
        assert hi**2 <= 2*(exp[1]*norm[0])**2
        runs.append((result, records, exp, norm))
    assert all(overlap(a,b) for a,b in zip(runs[0][1],runs[1][1]))
    assert overlap(runs[0][2],runs[1][2]) and overlap(runs[0][3],runs[1][3])
    ql, qh = min(r[2][0] for r in runs), max(r[2][1] for r in runs)
    all_projections = [rational(r[0]['projection_squared_upper']) for r in runs]
    all_projections += [rational(c['projection_squared_upper']) for c in witness['checks']]
    t = max(all_projections)
    endpoints = band(ql, qh, t)
    width = F(endpoints[1])-F(endpoints[0])
    assert width > 0
    result = dict(state=8, prime=2, normalized_hecke='(u(2z)+u(z/2)+u((z+1)/2))/sqrt(2)',
                  candidate_hash=PIN, witness_hash=digest(INPUT/'witness.json'),
                  coverage_hash=digest(OUT/'coverage.json'),
                  run_hashes={o:digest(OUT/o/'expectation.json') for o in ('x','t')},
                  nine_cross_order_overlaps=True, reciprocal_pairs_per_order=[[0,5],[1,8],[3,7]],
                  expectation_exact=list(map(str,(ql,qh))), expectation_width=str(qh-ql),
                  expectation_midpoint_display=float((ql+qh)/2), projection_squared_upper=str(t),
                  operator_norm_upper='2.121320343559643', coefficient_interval=endpoints,
                  coefficient_width=str(width))
    save(OUT/'certificate.json',result)
    print('Full-domain certificate', endpoints, float(width), flush=True)


def numerical_checks(patches, records, center):
    data = read(CANDIDATE)
    cf = np.array(data['states'][STATE_INDEX]['coefficients']).reshape(data['nx'],data['ny'])
    assert all(F(float(c)) == rational(v) for c,v in
               zip(cf.flat,data['states'][STATE_INDEX]['coefficient_rationals']))
    cap, bottom = float(data['Y']), float(F(data['y_basis_bottom']))

    def evaluate(z):
        x, y = z.real, z.imag
        return np.where(y<=cap, x*(.5-x)*(x*x+y*y-1)*(cap-y)**2*
                        legval2d(4*x-1,(2*y-cap-bottom)/(cap-bottom),cf), 0.)

    def image(term, z):
        w = 2*z if term == 'up' else (z+term)/2
        return pullback(w.ravel()).reshape(z.shape)

    saved = {}
    seed = 20261201082
    rng = np.random.default_rng(seed)
    errors = []
    for p in patches:
        l,r = map(F,p['x'])
        x = rng.uniform(float(l),float(r),320)
        y,_ = coordinates(p,x,rng.random(320))
        z = x + 1j*y
        w = image(p['term'],z)
        a,b,c,d = p['matrix']
        errors.append(float(np.max(abs(w-(a*z+b)/(c*z+d)))))
        assert np.all(np.sign(w.real)==p['sign'])
        saved[p['name']] = z
    assert max(errors)<1e-12
    for name, low, high in [('zero_source',7,10),('zero_upward',3.5,7)]:
        z = rng.uniform(0,.5,256) + 1j*rng.uniform(low,high,256)
        w = image('up',z) if name=='zero_upward' else z
        assert np.all(evaluate(abs(w.real)+1j*w.imag)==0)
        saved[name] = z
    np.savez(OUT/'holdout_points.npz', **saved)
    grids = []
    for nx, nt in [(61,89),(87,127)]:
        sx, wx = roots_legendre(nx)
        st, wt = roots_legendre(nt)
        t = (st[None,:]+1)/2
        weights = wx[:,None]*wt[None,:]
        values = []
        for p in patches:
            a,b = map(lambda v:float(F(v)),p['x'])
            x = a+(sx[:,None]+1)*(b-a)/2
            y,jac = coordinates(p,x,t)
            z = x+1j*y
            w = image(p['term'],z)
            product = evaluate(z)*np.sign(w.real)*evaluate(abs(w.real)+1j*w.imag)
            values.append(float(np.sum(weights*(b-a)*jac/(4*y*y)*product)))
        x = (sx[:,None]+1)/4
        g = np.sqrt(1-x*x)
        y = g+(cap-g)*t
        mass = float(np.sum(weights*(cap-g)/(8*y*y)*evaluate(x+1j*y)**2))
        estimate = sum(values)/(np.sqrt(2)*mass)
        error = max(abs(v-float(sum(iv)/2)) for v,iv in zip(values,records))
        assert abs(estimate-center)<1e-10 and error<1e-10 and abs(mass-1)<1e-10
        grids.append(dict(orders=[nx,nt],raw_patch_integrals=values,max_patch_error=error,
                          mass=mass,expectation=estimate))
    return dict(seed=seed,interior_points=9*320,zero_region_points=512,
                largest_coordinate_error=max(errors), grids=grids)


def compare():
    certificate_path = OUT/'certificate.json'
    cert = read(certificate_path)
    coverage = read(OUT/'coverage.json')
    assert cert['coverage_hash']==digest(OUT/'coverage.json') and cert['candidate_hash']==digest(CANDIDATE)
    rows = [read(OUT/'x'/f'patch_{i}.json') for i in range(9)]
    assert [digest(OUT/'x'/f'patch_{i}.json') for i in range(9)]==read(OUT/'x'/'expectation.json')['patch_hashes']
    assert all(digest(OUT/o/'expectation.json')==h for o,h in cert['run_hashes'].items())
    records = [(rational(r['lower']),rational(r['upper'])) for r in rows]
    checks = numerical_checks(coverage['patches'],records,cert['expectation_midpoint_display'])
    original_path = INPUT/'eight_state_summary.json'
    local_path = INPUT/'local_coefficients.json'
    summary = read(original_path)
    assert summary['eighth_local_hash']==digest(local_path) and summary['prime_order']==[2,3,5]
    prior = read(local_path)['intervals'][0]
    assert prior==summary['coefficient_intervals'][7][0]
    lo, hi = map(F,cert['coefficient_interval'])
    a,b = map(F,prior)
    f = summary['eighth_fourier_holdout']['coefficients'][0]
    inside = lo <= F(f) <= hi
    assert a<lo<hi<b
    report = dict(certificate_hash=digest(certificate_path), local_interval=prior,
                  local_width=str(b-a), width_ratio_exact=str((b-a)/(hi-lo)),
                  improvement_factor=float((b-a)/(hi-lo)), fourier_estimate=f, fourier_inside=inside,
                  fourier_minus_expectation_midpoint=float(F(f)-sum(map(F,cert['expectation_exact']))/2),
                  fourier_distance_to_lower=float(F(f)-lo), fourier_distance_to_upper=float(hi-F(f)),
                  original_summary_hash=digest(original_path), local_source_hash=digest(local_path),
                  numerical_checks=checks)
    save(OUT/'comparison.json',report)
    # Retain the old signed-trace checks for other primes. Recheck all three
    # p=2 traces with the newly narrowed interval before carrying them forward.
    from check_selberg_geometry import hull
    summary['coefficient_intervals'][7][0]=cert['coefficient_interval']
    summary['whole_domain'].append([8,2])
    ctx.prec=384
    def bounds(interval):
        a,b=(arb(qtext(v)) for v in interval)
        return a.union(b)
    for d in (4,16,20):
        levels=summary['eigenvalue_intervals']
        rest=arb(qtext(str(hull(d,1)[1])))-sum((-arb(qtext(v[1]))/d).exp() for v in levels)
        assert rest>0
        known=sum((-bounds(v)/d).exp()*bounds(c[0]) for v,c in zip(levels,summary['coefficient_intervals']))
        envelope=known+arb(0, (3*rest/arb(2).sqrt()).upper())
        l,h=hull(d,2)
        assert envelope.overlaps(bounds([str(l),str(h)]))
    summary.update(eighth_full_prime2_hash=digest(certificate_path),
                   eighth_full_comparison_hash=digest(OUT/'comparison.json'),
                   previous_eight_state_summary_hash=digest(original_path),
                   prime2_trace_times_rechecked=['1/4','1/16','1/20'])
    save(OUT/'eight_state_summary.json',summary)
    print('Width improvement',report['improvement_factor'],'Fourier inside',inside,'grids',checks['grids'])


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action', choices=['geometry','certify','compare'])
    action=parser.parse_args().action
    if action=='geometry':
        OUT.mkdir(exist_ok=True)
        audit=geometry_audit()
        save(OUT/'coverage.json',audit)
        print('Exact coverage',len(audit['patches']),audit['common_segments'],len(audit['vertices']),
              len(audit['controls_rejected']))
    elif action=='certify':
        certify()
    else:
        compare()
