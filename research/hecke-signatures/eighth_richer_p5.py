"""Compute both orders of the whole-domain prime-5 expectation on the richer eighth trial."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path

from certify_odd_prime import digest, save
from certify_quasimode import fmpq, fmpq_mpoly_ctx, polynomial, qtext
from check_odd_prime import read
from eighth_full_prime import SOURCES, power_rows
from eighth_p5_cover import audit
from eighth_richer_p3 import WITNESS_PIN
from eighth_richer_pilot import CASES, COMPARE, FIT, PIN, integrate
from eighth_richer_trial import OUT as RICHER

OUT = RICHER / 'prime5'
CONFIG = OUT / 'configuration.json'
PROTOCOL = Path('eighth_richer_p5_protocol.txt')


def configuration():
    assert digest(FIT) == PIN and digest(COMPARE) == WITNESS_PIN
    fit = read(COMPARE)['richer']
    data = read(FIT)
    assert fit['sha256'] == PIN and (data['nx'], data['ny'], fit['index']) == (22, 60, 7)
    wave, _, _, cap = polynomial(data, 7)
    x, y = fmpq_mpoly_ctx.get(('x', 'y'), 'lex').gens()
    bottom = qtext(data['y_basis_bottom'])
    sx, sy = 4*x-1, (2*y-cap-bottom)/(cap-bottom)
    interior = 0*x
    for row in reversed(power_rows(data)):
        poly_y = 0*y
        for coeff in reversed(row.coeffs()):
            poly_y = poly_y*sy + coeff
        interior = interior*sx + poly_y
    assert cap == 7 and wave == x*(fmpq(1,2)-x)*(x*x+y*y-1)*(cap-y)**2*interior
    geometry = audit()
    assert (len(geometry['patches']), len(geometry['seams']), len(geometry['vertices'])) == (43,47,99)
    assert len(geometry['reciprocal_pairs']) == 5 and geometry['jacobians'] == 43
    for patch in geometry['patches']:
        if patch['term'] == 'up':
            a,b,c,d = patch['matrix']
            assert (a,c,d) == (5,0,1)
            assert {patch['sign']*(5*Fraction(v)+b) for v in patch['x']} == {0,Fraction(1,2)}
    sources = [*SOURCES,'eighth_p5_cover.py','eighth_richer_p5.py','eighth_richer_p3.py','eighth_richer_pilot.py','eighth_richer_trial.py']
    return dict(state=8, prime=5, trial_hash=PIN, spectral_bound_hash=WITNESS_PIN,
                protocol_hash=digest(PROTOCOL), geometry=geometry, power_basis_equal=True,
                orders=[list(case) for case in CASES], tolerance='1e-16', sources={p:digest(p) for p in sources})


def patchfile(order, patch):
    return OUT / order / (patch['name']+'.json')


def run(workers):
    config = configuration()
    OUT.mkdir(exist_ok=True)
    if CONFIG.exists() and read(CONFIG) != config:
        raise ValueError('Saved run differs from the requested configuration')
    save(CONFIG, config)
    tag = digest(CONFIG)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {}
        for patch in config['geometry']['patches']:
            for order, bits, tiles in CASES:
                path = patchfile(order, patch)
                path.parent.mkdir(exist_ok=True)
                if not path.exists():
                    jobs[pool.submit(integrate, patch, order, bits, tiles)] = path
        for job in as_completed(jobs):
            path = jobs[job]
            save(path, dict(**job.result(), config=tag))
            print(path, flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    run(parser.parse_args().workers)
