"""Freeze independent Galerkin results, then evaluate holdouts/comparisons."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
from galerkin_experiment import solve,evaluate,laplacian
from maass_experiment import Basis,matvec,pullback
from validate_experiment import primes_up_to


def draw(seed,count,ymax=3.4):
    rng=np.random.default_rng(seed);x=rng.uniform(.015,.485,count)
    g=np.sqrt(1-x*x)
    return x+1j*rng.uniform(g+.015,ymax,count)


def extend(points,vector,config):
    # Enforce the chosen symmetry extension only for operator evaluation.
    # This is NOT an independent automorphy check.
    z=pullback(points);sgn=np.sign(z.real);z=np.abs(z.real)+1j*z.imag
    values=np.zeros(len(z));mask=z.imag<=config['ceiling']
    values[mask]=evaluate(z[mask],vector,config)
    return sgn*values, int(np.sum(~mask))


def main(output):
    out=Path(output);records=[]
    for ceiling in [3.,3.5,4.,4.5,5.,5.5,6.,7.,8.]:
        rec,_=solve(28,56,ceiling)
        records.append(rec)
        print(f'ceiling {ceiling}: '+', '.join(f'{r:.11f}' for r in rec['spectral_parameters']),flush=True)
    # Independent quadrature change and moderate basis size at the fixed ceiling.
    qrecord,qvec=solve(28,56,6.,qx=100,qt=180)
    final,vec=solve(24,48,6.,qx=88,qt=160)
    # This fixed choice avoids the largest matrix's extra roundoff. It is not
    # chosen by reference agreement. Both complete results remain available.
    np.savez(out/'frozen_eigenvectors.npz',vectors=vec,config=json.dumps(final['config']))
    (out/'frozen_eigenpairs.json').write_text(json.dumps(final,indent=2)+'\n')
    (out/'sensitivity.json').write_text(json.dumps(dict(ceilings=records,quadrature=qrecord),indent=2)+'\n')
    # All comparisons start only after writing the new eigenpairs.
    previous=json.loads(Path('results/constructed_states.json').read_text())['states']
    previous_primes=json.loads(Path('results/operator_prime_signatures.json').read_text())['states']
    align=draw(48261,64);test=draw(48262,200)
    hp=draw(48263,16,ymax=1.9);ht=draw(48264,32,ymax=1.9)
    np.savez(out/'validation_points.npz',normalization=align,spatial=test,hecke_extraction=hp,hecke_holdout=ht)
    rows=[]
    for j,ev in enumerate(final['eigenvalues']):
        c=vec[:,j];r=final['spectral_parameters'][j]
        f=evaluate(test,c,final['config']);df=laplacian(test,c,final['config'])
        row=dict(index=j+1,r=r,lambda_value=ev,
            strong_PDE_holdout=float(np.linalg.norm(df-ev*f)/(ev*np.linalg.norm(f))),
            r_quadrature_and_dimension_difference=abs(r-qrecord['spectral_parameters'][j]))
        if j<len(previous):
            old=previous[j];oc=np.array(old['coefficients'])
            old_align=matvec(Basis(align,len(oc),360)(old['r']),oc)
            new_align=evaluate(align,c,final['config'])
            scale=np.sum(old_align*new_align)/np.sum(new_align**2)
            old_test=matvec(Basis(test,len(oc),360)(old['r']),oc)
            row['normalization_scale']=float(scale)
            row['waveform_holdout']=float(np.linalg.norm(scale*f-old_test)/np.linalg.norm(old_test))
            row['r_difference_previous']=abs(r-old['r'])
        hpoints=np.r_[hp,ht];hf=evaluate(hpoints,c,final['config']);nfit=len(hp)
        primes=[]
        for p in primes_up_to(97):
            args=np.concatenate([p*hpoints]+[(hpoints+b)/p for b in range(p)])
            values,excluded=extend(args,c,final['config'])
            tp=values.reshape(p+1,-1).sum(axis=0)/np.sqrt(p)
            estimate=float(np.sum(tp[:nfit]*hf[:nfit])/np.sum(hf[:nfit]**2))
            item=dict(prime=p,coefficient=estimate,
                holdout_residual=float(np.linalg.norm(tp[nfit:]-estimate*hf[nfit:])/np.linalg.norm(hf[nfit:])),
                arguments_above_ceiling=excluded)
            if j<len(previous_primes):
                oldcp=next(x['coefficient'] for x in previous_primes[j]['primes'] if x['prime']==p)
                item['difference_previous']=abs(estimate-oldcp)
            primes.append(item)
        row['primes']=primes;rows.append(row)
        print(f'state {j+1}: PDE={row["strong_PDE_holdout"]:.3g}, spatial={row.get("waveform_holdout",float("nan")):.3g}, '
              f'Hecke={max(p["holdout_residual"] for p in primes):.3g}',flush=True)
    (out/'validation.json').write_text(json.dumps(dict(states=rows,
        frozen_sha256=hashlib.sha256((out/'frozen_eigenpairs.json').read_bytes()).hexdigest(),
        note='Symmetry extension and zero continuation above ceiling are used for Hecke evaluation; not an automorphy holdout.'),indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='results_galerkin')
    main(ap.parse_args().output)
