"""Geometry-only odd Maaß reconstruction. No reference spectral/arithmetic data.

Run: python3 maass_experiment.py --output results
Dependencies: numpy, scipy, mpmath; plotting is a separate optional script.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import minimize_scalar, least_squares
from scipy.special import roots_legendre


def pullback(z):
    """Reduce to |Re z|<=1/2, |z|>=1 using only PSL(2,Z) generators."""
    z = np.asarray(z, dtype=complex).copy()
    for _ in range(80):
        z -= np.floor(z.real + .5)
        mask = np.abs(z) < 1 - 1e-14
        if not np.any(mask):
            return z
        z[mask] = -1 / z[mask]
    raise RuntimeError('pullback did not terminate')


class KQuadrature:
    """e^(pi r/2) K_ir(x) via a shifted integration contour, theta=1.2.

    = exp(r*(pi/2-theta)) int_0^infty exp(-x*cos(theta)*cosh(t))
      *cos(r*t-x*sin(theta)*sinh(t)) dt.
    Variable endpoint sets damping exponent >= max(46, x*cos(theta)+40).
    The integral formula is analytic; truncation/quadrature are numerical.
    """
    def __init__(self, x, order=240, theta=1.2):
        x = np.asarray(x, float)
        self.shape = x.shape
        self.theta = theta
        x = x.ravel()[:, None]
        nodes, weights = roots_legendre(order)
        end = np.arccosh(np.maximum(46., x*np.cos(theta)+40.)/(x*np.cos(theta)))
        self.t = (nodes[None, :]+1)*end/2
        self.w = weights[None, :]*end/2*np.exp(-x*np.cos(theta)*np.cosh(self.t))
        self.phase = x*np.sin(theta)*np.sinh(self.t)

    def __call__(self, r):
        v = np.sum(self.w*np.cos(r*self.t-self.phase), axis=1)
        return (np.exp(r*(np.pi/2-self.theta))*v).reshape(self.shape)


class Basis:
    def __init__(self, z, n, order=240):
        self.z = np.asarray(z, complex)
        self.n = n
        modes = np.arange(1, n+1)[None, :]
        self.pref = np.sqrt(self.z.imag)[:, None]*np.sin(2*np.pi*self.z.real[:, None]*modes)
        self.k = KQuadrature(2*np.pi*self.z.imag[:, None]*modes, order)

    def __call__(self, r):
        return self.pref*self.k(r)


class Collocation:
    def __init__(self, n=32, q=72, heights=(.18,.23), order=240, offset=.5):
        self.config = dict(n=n, q=q, heights=list(heights), order=order, offset=offset)
        x = (np.arange(q)+offset)/(2*q)  # positive half; oddness handles negative x
        self.z = np.concatenate([x+1j*y for y in heights])
        self.base = Basis(self.z, n, order)
        self.mapped = Basis(pullback(self.z), n, order)

    def fit(self, r):
        b, p = self.base(r), self.mapped(r)
        a = b-p
        scales = np.linalg.norm(a[:, 1:], axis=0)
        scales = np.maximum(scales, 1e-280)
        fit, _, rank, s = np.linalg.lstsq(a[:, 1:]/scales, -a[:, 0], rcond=1e-13)
        c = np.r_[1., fit/scales]
        residual = matvec(a,c)
        denom = np.sqrt((np.linalg.norm(matvec(b,c))**2+np.linalg.norm(matvec(p,c))**2)/2)
        score = np.linalg.norm(residual)/max(denom, 1e-280)
        return dict(r=float(r), coefficients=c, score=float(score),
                    rank=int(rank), condition=float(s[0]/s[-1]),
                    column_norms=np.linalg.norm(a, axis=0), residual=residual)


def json_safe(obj):
    if isinstance(obj, np.ndarray): return obj.tolist()
    if isinstance(obj, (np.integer, np.floating)): return obj.item()
    raise TypeError(type(obj).__name__)


def matvec(a,c):
    # Explicit contraction avoids spurious floating-point status warnings from
    # this environment's Accelerate BLAS-backed NumPy matrix-vector operation.
    out=np.einsum('ij,j->i',a,c,optimize=False)
    if not np.all(np.isfinite(out)): raise FloatingPointError('nonfinite matvec')
    return out


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=json_safe)+'\n')


def relative(a, b):
    return float(np.linalg.norm(a-b)/max(np.sqrt((np.linalg.norm(a)**2+np.linalg.norm(b)**2)/2), 1e-280))


def scan(output):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    base = Collocation()
    grid = np.linspace(4.,18.,281)
    scores = []
    with (output/'scan.csv').open('w') as f:
        writer = csv.writer(f); writer.writerow(['r','relative_training_residual'])
        for i,r in enumerate(grid):
            score = base.fit(r)['score']; scores.append(score)
            writer.writerow([r, score]); f.flush()
            if i%40==0: print(f'scan r={r:.2f}, elapsed={time.monotonic()-start:.1f}s',flush=True)
    candidates = []
    for i in range(1,len(grid)-1):
        if scores[i]<scores[i-1] and scores[i]<scores[i+1]:
            opt = minimize_scalar(lambda r: base.fit(r)['score'], bounds=(grid[i-1],grid[i+1]),
                                  method='bounded', options={'xatol':1e-12})
            fit = base.fit(opt.x)
            candidates.append(fit)
            print(f'candidate r={opt.x:.12f}, score={fit["score"]:.3g}',flush=True)
    write_json(output/'scan_candidates.json', candidates)
    fine = Collocation(n=40,q=96,heights=(.16,.21),order=320,offset=.37)
    states=[]
    for k,candidate in enumerate(candidates):
        if candidate['score']>1e-5: continue
        r0=candidate['r']
        # Least-squares refinement avoids sqrt(machine epsilon)*r lower limit
        # of scipy bounded minimization. Coefficients solved afresh at each r.
        opt=least_squares(lambda v:fine.fit(v[0])['residual'], [r0],
                          bounds=([r0-.01],[r0+.01]), xtol=1e-14,ftol=1e-14,gtol=1e-14,
                          diff_step=1e-6, max_nfev=50)
        fit=fine.fit(opt.x[0]); fit['lambda']=.25+fit['r']**2
        fit['coarse_r']=r0; fit['coarse_coefficients']=candidate['coefficients']
        states.append(fit)
        print(f'refined r={fit["r"]:.13f}, score={fit["score"]:.3g}',flush=True)
    write_json(output/'constructed_states.json', dict(
        base=base.config, fine=fine.config, states=states,
        elapsed_seconds=time.monotonic()-start, python=platform.python_version(),
        numpy=np.__version__, scipy=scipy.__version__, platform=platform.platform(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    print(f'Frozen {len(states)} candidates in {output}/constructed_states.json',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--output',default='results')
    args=ap.parse_args(); scan(args.output)
