"""Whole-domain T_2 integral for the frozen eighth odd level. Run x, then t."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from certify_quasimode import Moments, arb, ctx, fmpq, legendre, polynomial, qpair, qtext
from flint import acb, acb_poly, fmpq_poly
from certify_isolation import dyadic
from certify_inversion import coords, interval
from certify_odd_prime import digest, height, save
from check_odd_prime import audit_interfaces, read
from seventh_full_prime import geometry

OUT = Path('results_eighth_full')
INPUT = Path('results_eighth')
CANDIDATE = INPUT / 'candidate_eight_Y7_18x48.json'
PIN = '9ac54a13110b310bc28d8c1fbf73d74c6c4bf3f90f8c0d8ea48480ee82e28f84'
STATE_INDEX = 7
SOURCES = ['eighth_full_prime.py', 'seventh_full_prime.py', 'check_odd_prime.py',
           'odd_prime_cover.py', 'certify_whole_domain.py', 'certify_quasimode.py',
           'certify_odd_prime.py', 'certify_isolation.py', 'certify_inversion.py']


def power_rows(data):
    """Exact Legendre-to-power change of basis in the scaled x,y variables."""
    nx, ny = data['nx'], data['ny']
    coefficients = list(map(qpair, data['states'][STATE_INDEX]['coefficient_rationals']))
    assert len(coefficients) == nx * ny
    variable = fmpq_poly([0, 1])
    px, py = legendre(variable, nx), legendre(variable, ny)
    legendre_rows = [sum((coefficient * p for coefficient, p in
                         zip(coefficients[i*ny:(i+1)*ny], py)), fmpq_poly()) for i in range(nx)]
    return [sum((px[i][k] * legendre_rows[i] for i in range(k, nx)), fmpq_poly())
            for k in range(nx)]


def wavefunction(data):
    rows = [acb_poly([acb(c) for c in row.coeffs()]) for row in power_rows(data)]
    cap, bottom = map(qtext, (data['Y'], data['y_basis_bottom']))
    assert cap == 7

    def evaluate(x, y):
        scaled_y = (2*y - cap - bottom) / (cap - bottom)
        value = acb_poly([row(scaled_y) for row in rows])(4*x - 1)
        return x*(fmpq(1, 2)-x)*(x*x+y*y-1)*(cap-y)**2 * value

    return evaluate


def integrate_patch(patch, order, bits, tiles):
    ctx.prec = bits
    evaluate = wavefunction(read(CANDIDATE))
    left, right = map(qtext, patch['x'])
    low, high = [tuple(map(qtext, patch[k])) for k in ('low', 'high')]
    sign = patch['sign']
    tol = arb('1e-16')
    options = dict(abs_tol=tol, rel_tol=tol, eval_limit=6000, depth_limit=20)
    calls = 0

    def integrand(outer, inner):
        nonlocal calls
        calls += 1
        x, t = (outer, inner) if order == 'x' else (inner, outer)
        lower = height(low, x)
        jac = height(high, x) - lower
        y = lower + t*jac
        image_x, image_y = coords(patch['matrix'], x, y)
        return evaluate(x, y)*sign*evaluate(sign*image_x, image_y)*jac / (y*y)

    total = arb(0)
    for tile in range(tiles):
        a = left + (right-left)*tile/tiles
        b = left + (right-left)*(tile+1)/tiles
        c, d = fmpq(0), fmpq(1)
        if order == 't':
            a, b, c, d = c, d, a, b

        def outer(z, analytic):
            if not analytic:
                return acb.integral(lambda w, flag: integrand(z, w), acb(c), acb(d), **options)
            # A uniform enclosure for every outer point on the complex test box.
            bound = acb(0)
            for j in range(8):
                l, r = c+(d-c)*j/8, c+(d-c)*(j+1)/8
                value = integrand(z, acb(interval(l, r)))
                if not value.is_finite():
                    return acb('nan')
                bound += (r-l)*value
            return bound

        piece = acb.integral(outer, acb(a), acb(b), **options)
        if not piece.is_finite() or not piece.imag.contains(0):
            raise ArithmeticError(f"Unresolved integral on {patch['name']}, tile {tile}")
        total += piece.real
    return dict(order=order, bits=bits, x_tiles=tiles, patch=patch, calls=calls,
                lower=dyadic(total.lower()), upper=dyadic(total.upper()), display=total.str(26))


def run(order, workers):
    bits, tiles = (256, 1) if order == 'x' else (384, 2)
    directory = OUT / order
    directory.mkdir(parents=True, exist_ok=True)
    witness = read(INPUT / 'witness.json')
    prediction_file = INPUT / 'prediction.json'
    assert witness['state'] == 8 and digest(CANDIDATE) == PIN == witness['candidate_sha256']
    assert digest(prediction_file) == witness['counted_from']
    patches = geometry()
    assert len(patches) == 9 and audit_interfaces(patches) == 7
    settings = dict(state=8, index=STATE_INDEX, cutoff=7, prime=2, bits=bits, x_tiles=tiles,
                    order=order, requested_tolerance='1e-16', candidate_hash=PIN,
                    sources={p: digest(p) for p in SOURCES}, patches=patches)
    config = directory / 'config.json'
    if config.exists() and read(config) != settings:
        raise ValueError('Existing run used a different configuration')
    save(config, settings)
    config_hash = digest(config)
    paths = [directory / f'patch_{i}.json' for i in range(len(patches))]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(integrate_patch, p, order, bits, tiles): i
                for i, p in enumerate(patches) if not paths[i].exists()}
        for job in as_completed(jobs):
            i = jobs[job]
            row = job.result()
            save(paths[i], dict(**row, config=config_hash))
            print(order, row['patch']['name'], row['display'], flush=True)

    ctx.prec = 1024
    u, residual, mu, cap = polynomial(read(CANDIDATE), STATE_INDEX)
    products = [u*u, u*residual, residual*residual]
    degrees = list(zip(*(p.degrees() for p in products)))
    method = 'recurrence' if order == 'x' else 'hypergeometric'
    moments = Moments(cap, *(max(map(int, values)) for values in degrees), method)
    norm, cross, energy = [moments.integrate(p) for p in products]
    assert norm > 0
    rho = arb(mu) + cross/norm
    variance = energy/norm - (cross/norm)**2
    prediction = read(prediction_file)
    gap = min((rho - arb(qtext(prediction['seventh'][1]))).lower(),
              (arb(qtext(prediction['ninth_strict_lower'])) - rho).lower())
    projection = variance/gap**2
    assert gap > 0 and variance > 0 and 0 < projection < 1
    rows = [read(p) for p in paths]
    for row, patch in zip(rows, patches):
        assert row['config'] == config_hash and row['order'] == order and row['patch'] == patch
    lo, hi = [sum(arb(qpair(row[k])) for row in rows)/(arb(2).sqrt()*norm) for k in ('lower','upper')]
    assert lo.lower() < hi.upper()
    save(directory/'expectation.json', dict(config=config_hash, patch_hashes=[digest(p) for p in paths],
         expectation=[dyadic(lo.lower()), dyadic(hi.upper())], method=method,
         norm=[dyadic(norm.lower()), dyadic(norm.upper())], norm_display=norm.str(40),
         rho=rho.str(40), variance=variance.str(40), gap_lower=dyadic(gap),
         projection_squared_upper=dyadic(projection.upper()), prediction_hash=digest(prediction_file),
         witness_hash=digest(INPUT/'witness.json')))
    print(order, 'complete', float((lo+hi)/2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('order', choices=('x', 't'))
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    run(args.order, args.workers)
