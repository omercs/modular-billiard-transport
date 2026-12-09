"""Build one eighth-state residual fit from a fresh geometry-only Ritz solve."""
import argparse
from pathlib import Path

import numpy as np

from certify_odd_prime import digest, save
from polynomial_quasimode import components, quadrature, solve

OUT = Path('results_eighth_precision_trial')
FIT = OUT/'candidate_26x72.json'
PROTOCOL = Path('eighth_precision_trial_protocol.txt')
NX, NY = 26, 72


def construct(output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    data = solve(NX,NY,7.,8,'svd',1e-11)
    state = data['states'][7]
    print('Eighth Ritz seed constructed',flush=True)
    x,y,w = quadrature(64,160,7.)
    u,ux,uy,A = components(x,y,NX,NY,7.)
    del ux,uy
    scale = np.sqrt(w)/y
    u *= scale[:,None]
    A *= scale[:,None]
    A -= state['mu']*u
    values = np.dot(u,np.array(state['coefficients']))
    constraint = np.dot(u.T,values)/np.dot(values,values)
    scales = np.linalg.norm(A,axis=0)
    assert np.min(scales)>0
    A /= scales
    left,s,vt = np.linalg.svd(A,full_matrices=False)
    del left
    keep = s > s[0]*1e-13
    v = vt[keep]
    g = np.dot(v,constraint/scales)/s[keep]
    coeff = np.dot(v.T,g/(np.dot(g,g)*s[keep]))/scales
    attained = float(np.dot(constraint,coeff))
    assert np.isfinite(coeff).all() and abs(attained-1)<1e-8
    sampled = np.linalg.norm(np.dot(A,scales*coeff))/np.linalg.norm(np.dot(u,coeff))
    data['residual_fit'] = dict(protocol_sha256=digest(PROTOCOL),grid=[64,160],
                                 constructor_sha256=digest(__file__),basis_source_sha256=digest('polynomial_quasimode.py'),
                                 seed_ordinal=8,seed_raw_residual=state['floating_residual_bound'],
                                 relative_cutoff=1e-13,retained=int(keep.sum()),constraint=attained,
                                 smallest_relative_singular=float(s[-1]/s[0]))
    data['states'][7] = dict(mu=state['mu'],mu_rational=state['mu_rational'],coefficients=coeff.tolist(),
                              coefficient_rationals=[list(map(str,float(c).as_integer_ratio())) for c in coeff],
                              floating_residual_bound=float(sampled))
    save(output,data)
    print('Frozen',digest(output),'sampled residual',sampled,flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=FIT)
    construct(parser.parse_args().output)
