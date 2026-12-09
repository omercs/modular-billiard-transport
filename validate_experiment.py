"""Out-of-sample validation. Reads frozen construction, never changes it."""
import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path
import mpmath as mp
import numpy as np
from scipy.optimize import least_squares
from maass_experiment import Basis, Collocation, KQuadrature, matvec, pullback, relative, write_json


def primes_up_to(n):
    return [p for p in range(2,n+1) if all(p%d for d in range(2,math.isqrt(p)+1))]


def hecke_relations(c, cutoff=20):
    c=np.r_[0.,c]; rows=[]
    for m in range(2,cutoff+1):
        for n in range(m,cutoff//m+1):
            rhs=sum(c[m*n//(d*d)] for d in range(1,math.gcd(m,n)+1) if m%d==0 and n%d==0)
            rows.append(dict(m=m,n=n,error=float(abs(c[m]*c[n]-rhs))))
    return rows


def from_primes(values,n):
    c=np.ones(n+1)
    for p,a in values.items():
        powers={0:1.,1:float(a)}
        for k in range(2,int(math.log(n,p))+2): powers[k]=a*powers[k-1]-powers[k-2]
        for j in range(1,n+1):
            m=j;k=0
            while m%p==0: m//=p;k+=1
            c[j]*=powers[k]
    return c[1:]


def mp_wave(z,r,c):
    # Independent special function, direct Fourier evaluation. No pullback.
    r=mp.mpf(float(r)); ans=[]
    scale=mp.exp(mp.pi*r/2)
    for zz in z:
        x=mp.mpf(float(zz.real)); y=mp.mpf(float(zz.imag))
        terms=[mp.mpf(float(cn))*mp.re(mp.besselk(1j*r,2*mp.pi*n*y))*mp.sin(2*mp.pi*n*x)
               for n,cn in enumerate(c,1)]
        ans.append(float(scale*mp.sqrt(y)*mp.fsum(terms)))
    return np.array(ans)


def evaluate(z,r,c,order=360):
    return matvec(Basis(z,len(c),order)(r),c)


def main(output):
    out=Path(output); path=out/'constructed_states.json'
    frozen=path.read_bytes(); data=json.loads(frozen)
    rng=np.random.default_rng(20261128)
    z=rng.uniform(-.49,.49,160)+1j*rng.uniform(.27,1.65,160)
    rng_final=np.random.default_rng(864203)
    z_final=rng_final.uniform(-1.7,1.7,200)+1j*rng_final.uniform(.29,1.9,200)
    np.savez(out/'holdout_points.npz',development=z,confirmation=z_final)
    n=len(data['states'][0]['coefficients'])
    bases=[Basis(zz,n,360) for zz in (z,-1/z,pullback(z),z_final,pullback(z_final))]
    independent_config=Collocation(n=44,q=112,heights=(.155,.205),order=400,offset=.61)
    rows=[]; mp.mp.dps=40
    for i,state in enumerate(data['states'],1):
        r=state['r'];c=np.array(state['coefficients'])
        values=[matvec(b(r),c) for b in bases]
        rels=hecke_relations(c,20)
        refit=least_squares(lambda v:independent_config.fit(v[0])['residual'],[r],
                           bounds=([r-.005],[r+.005]),gtol=1e-14,ftol=1e-14,xtol=1e-14,
                           diff_step=1e-6,max_nfev=40)
        sensitivity=independent_config.fit(refit.x[0])
        arc_x=np.linspace(.013,.487,43)
        arc=arc_x+1j*np.sqrt(1-arc_x**2)
        amp=float(np.sqrt(np.mean(values[0]**2)))
        row=dict(index=i,r=r,lambda_value=state['lambda'],training=state['score'],
                 holdout_S=relative(values[0],values[1]),
                 holdout_pullback=relative(values[0],values[2]),
                 final_confirmation=relative(values[3],values[4]),
                 boundary_arc_rms_over_holdout_rms=float(np.sqrt(np.mean(evaluate(arc,r,c)**2))/amp),
                 hecke_relations=rels,hecke_max_20=max(t['error'] for t in rels),
                 sensitivity_r=sensitivity['r'],delta_r=abs(r-sensitivity['r']),
                 sensitivity_coefficients=sensitivity['coefficients'],
                 coefficient_delta=np.abs(c-sensitivity['coefficients'][:n]))
        small=z[:5]
        mpvals=mp_wave(small,r,c); mpS=mp_wave(-1/small,r,c)
        row['mpmath_S']=relative(mpvals,mpS)
        row['mpmath_vs_quadrature']=relative(mpvals,values[0][:5])
        # Pointwise Hecke check uses reconstructed Fourier c_p, never fits it.
        # Modular reduction of Hecke arguments avoids low-y truncation; the
        # separate raw S test checks that this continuation is consistent.
        zh=z[10:34]; fv=evaluate(zh,r,c)
        row['pointwise_hecke']=[]
        for p in primes_up_to(13):
            args=np.concatenate([p*zh]+[(zh+b)/p for b in range(p)])
            tp=evaluate(pullback(args),r,c).reshape(p+1,-1).sum(axis=0)/np.sqrt(p)
            row['pointwise_hecke'].append(dict(p=p,coefficient=c[p-1],
                residual_over_f_norm=float(np.linalg.norm(tp-c[p-1]*fv)/np.linalg.norm(fv))))
        row['r_shift_control']=relative(matvec(bases[0](r+.03),c),matvec(bases[1](r+.03),c))
        control_rng=np.random.default_rng(20261129+i)
        primes=primes_up_to(n)
        shuffled=from_primes(dict(zip(primes,control_rng.permutation(c[np.array(primes)-1]))),n)
        row['shuffled_prime_control']=relative(matvec(bases[0](r),shuffled),matvec(bases[1](r),shuffled))
        controls=[]
        for _ in range(20):
            random_c=from_primes(dict(zip(primes,control_rng.uniform(-2,2,len(primes)))),n)
            controls.append(relative(matvec(bases[0](r),random_c),matvec(bases[1](r),random_c)))
        row['random_hecke_consistent_controls']=controls
        # Identifiability stress: perturb a high-prime coefficient by one.
        perturbed=c.copy(); perturbed[36]+=1.
        row['c37_plus_one_holdout']=relative(matvec(bases[0](r),perturbed),matvec(bases[1](r),perturbed))
        row['c37_plus_one_waveform_change']=relative(values[0],matvec(bases[0](r),perturbed))
        row['c37_column_norm_over_wave_norm']=float(np.linalg.norm(bases[0](r)[:,36])/np.linalg.norm(values[0]))
        rows.append(row)
        write_json(out/'validation.json',dict(construction_sha256=hashlib.sha256(frozen).hexdigest(),
                  independent_config=independent_config.config,mpmath_dps=40,states=rows))
        print(f'state {i}: r={r:.12f} S={row["holdout_S"]:.3g} final={row["final_confirmation"]:.3g} '
              f'mp={row["mpmath_S"]:.3g} Hecke={row["hecke_max_20"]:.3g} delta_r={row["delta_r"]:.3g}',flush=True)
    with (out/'prime_signatures.csv').open('w') as f:
        w=csv.writer(f); w.writerow(['state','r','prime','coefficient','sensitivity_absolute_difference'])
        for row,state in zip(rows,data['states']):
            for p in primes_up_to(n):
                w.writerow([row['index'],row['r'],p,state['coefficients'][p-1],row['coefficient_delta'][p-1]])
    assert path.read_bytes()==frozen, 'validation must not alter construction'


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--output',default='results')
    main(ap.parse_args().output)
