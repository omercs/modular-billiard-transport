"""Exploratory second stage: extract Hecke signatures from frozen waveforms.

No known prime coefficients. Fit T_p f = a_p f at 12 extraction points;
validate at 24 separate points, for every prime <=97. Only the first 16
reconstructed Fourier modes are used on the reduced fundamental domain.
This deliberately avoids ill-determined high-n collocation coefficients.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from maass_experiment import Basis, matvec, pullback, write_json
from validate_experiment import primes_up_to, evaluate, mp_wave
import mpmath as mp


def batch_eval(z,r,c):
    return np.concatenate([evaluate(z[j:j+128],r,c,order=320) for j in range(0,len(z),128)])


def main(output):
    out=Path(output); frozen=(out/'constructed_states.json').read_bytes(); data=json.loads(frozen)
    # Declared here before this stage's first run; not used in stage-one tuning.
    rng=np.random.default_rng(713102)
    z=pullback(rng.uniform(-.48,.48,36)+1j*rng.uniform(.9,1.65,36))
    np.savez(out/'hecke_extraction_points.npz',extraction=z[:12],holdout=z[12:])
    primes=primes_up_to(97); results=[]
    for i,state in enumerate(data['states'],1):
        r=state['r']; c=np.array(state['coefficients'][:16]); f=batch_eval(z,r,c)
        rows=[]
        for p in primes:
            args=np.concatenate([p*z]+[(z+b)/p for b in range(p)])
            tp=batch_eval(pullback(args),r,c).reshape(p+1,-1).sum(axis=0)/np.sqrt(p)
            estimate=float(np.sum(tp[:12]*f[:12])/np.sum(f[:12]**2))
            rows.append(dict(prime=p,coefficient=estimate,
                extraction_residual=float(np.linalg.norm(tp[:12]-estimate*f[:12])/np.linalg.norm(f[:12])),
                holdout_residual=float(np.linalg.norm(tp[12:]-estimate*f[12:])/np.linalg.norm(f[12:])),
                raw_coefficient=(state['coefficients'][p-1] if p<=len(state['coefficients']) else None),
                raw_difference=(abs(estimate-state['coefficients'][p-1]) if p<=len(state['coefficients']) else None)))
        # One independent higher-prime check per state (2 fresh points, p=37).
        mp.mp.dps=40; zm=np.array([.137+1.13j,-.219+1.41j]); p=37
        args=pullback(np.concatenate([p*zm]+[(zm+b)/p for b in range(p)]))
        # 12 terms suffice deep in the fundamental domain; separate from quadrature.
        tf=mp_wave(args,r,c[:12]).reshape(p+1,-1).sum(axis=0)/np.sqrt(p)
        fm=mp_wave(zm,r,c[:12]); ap=next(t['coefficient'] for t in rows if t['prime']==p)
        independent=float(np.linalg.norm(tf-ap*fm)/np.linalg.norm(fm))
        results.append(dict(index=i,r=r,primes=rows,mpmath_p37_holdout=independent))
        print(f'state {i}: 25 primes extracted, max holdout={max(t["holdout_residual"] for t in rows):.3g}, '
              f'mpmath T37={independent:.3g}',flush=True)
        write_json(out/'operator_prime_signatures.json',dict(
            construction_sha256=hashlib.sha256(frozen).hexdigest(),seed=713102,
            extraction_count=12,holdout_count=24,fourier_modes=16,states=results))
    with (out/'operator_prime_signatures.csv').open('w') as f:
        w=csv.writer(f); w.writerow(['state','r','prime','coefficient','holdout_residual','raw_collocation_difference'])
        for s in results:
            for p in s['primes']: w.writerow([s['index'],s['r'],p['prime'],p['coefficient'],p['holdout_residual'],p['raw_difference']])


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='results')
    main(ap.parse_args().output)
