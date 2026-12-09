"""Independent high-precision Fourier/Bessel reconstruction after certification.

Use the project's original geometry-only spectral estimate as the secant seed.
Fix the first sine coefficient to one. All remaining coefficients are unknowns.
"""
import json
import time
from functools import lru_cache
from pathlib import Path

import mpmath as mp


def experiment(n,height):
    start=time.monotonic()
    mp.mp.dps=55
    height=mp.mpf(height)
    seed=mp.mpf(str(json.loads(Path('results/constructed_states.json').read_text())['states'][0]['r']))
    def matrix(r,points):
        @lru_cache(None)
        def kernel(k,y):
            return mp.sqrt(y)*mp.besselk(1j*r,2*mp.pi*k*y).real
        rows=[]
        for x,y in points:
            z=mp.mpc(x,y)
            w=-1/z
            w-=mp.floor(w.real+mp.mpf('.5'))
            assert abs(w)>=1
            rows.append([kernel(k,y)*mp.sin(2*mp.pi*k*x)-
                         kernel(k,w.imag)*mp.sin(2*mp.pi*k*w.real) for k in range(1,n+1)])
        return mp.matrix(rows)
    points=[((mp.mpf(i)+mp.mpf('.5'))/(2*n),height) for i in range(n)]
    def solve(r):
        A=matrix(r,points)
        cf=mp.lu_solve(A[:n-1,1:],-A[:n-1,:1])
        coeff=mp.matrix([1,*list(cf)])
        return sum(A[n-1,k]*coeff[k] for k in range(n)),coeff
    # Two close seeds followed by secant updates on the withheld last equation.
    r0,r1=seed-mp.mpf('1e-8'),seed+mp.mpf('1e-8')
    f0,_=solve(r0)
    for i in range(8):
        f1,coeff=solve(r1)
        r2=r1-f1*(r1-r0)/(f1-f0)
        if abs(r2-r1)<mp.mpf('1e-33'):
            break
        r0,f0,r1=r1,f1,r2
    else:
        raise ArithmeticError('Secant iteration did not converge')
    # Different height and horizontal nodes; no training equations are reused.
    new_y=mp.mpf('.82')
    hold=[((mp.mpf(k)+mp.mpf('.37'))/20,new_y) for k in range(10)]
    resid=matrix(r1,hold)*coeff
    return dict(modes=n,height=str(height),digits=mp.mp.dps,r=mp.nstr(r1,40),
                coefficients={str(p):mp.nstr(coeff[p-1],40) for p in [2,3,5]},
                holdout_max_absolute_residual=mp.nstr(max(map(abs,resid)),12),
                seconds=time.monotonic()-start)


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('modes',type=int)
    ap.add_argument('height')
    a=ap.parse_args()
    result=experiment(a.modes,a.height)
    path=Path(f'results_odd_prime/fourier_{a.modes}.json')
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(result)
