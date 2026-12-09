"""Exploratory cusp-extension refinement with fresh final holdouts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from galerkin_experiment import solve,evaluate,laplacian
from validate_galerkin import draw,extend
from maass_experiment import Basis,matvec
from validate_experiment import primes_up_to


def main(output):
    out=Path(output)
    pilot=[]
    for nx,nt,Y in [(28,56,7.),(32,64,8.),(36,72,8.),(36,80,10.)]:
        record,_=solve(nx,nt,Y)
        pilot.append(record)
    final,vec=solve(32,64,8.)
    np.savez(out/'extended_eigenvectors.npz',vectors=vec,config=json.dumps(final['config']))
    (out/'extended_eigenpairs.json').write_text(json.dumps(final,indent=2)+'\n')
    previous=json.loads(Path('results/constructed_states.json').read_text())['states']
    previous_primes=json.loads(Path('results/operator_prime_signatures.json').read_text())['states']
    align=draw(49261,64);spatial=draw(49262,200)
    extraction=draw(49263,16,ymax=1.9);holdout=draw(49264,32,ymax=1.9)
    np.savez(out/'extended_holdouts.npz',normalization=align,spatial=spatial,
             hecke_extraction=extraction,hecke_holdout=holdout)
    rows=[]
    for j,e in enumerate(final['eigenvalues']):
        c=vec[:,j];r=final['spectral_parameters'][j]
        f=evaluate(spatial,c,final['config']);delta=laplacian(spatial,c,final['config'])
        row=dict(index=j+1,r=r,lambda_value=e,
                 strong_PDE_holdout=float(np.linalg.norm(delta-e*f)/(e*np.linalg.norm(f))))
        if j<5:
            old=previous[j];oc=np.array(old['coefficients'])
            olda=matvec(Basis(align,len(oc),360)(old['r']),oc)
            newa=evaluate(align,c,final['config']);scale=np.sum(olda*newa)/np.sum(newa**2)
            oldh=matvec(Basis(spatial,len(oc),360)(old['r']),oc)
            row['waveform_holdout']=float(np.linalg.norm(scale*f-oldh)/np.linalg.norm(oldh))
            row['r_difference_previous']=abs(r-old['r'])
        # Independent comparison against the N=36x72, Y=8 waveform on fresh
        # normalization and spatial holdouts, including the new sixth state.
        higher,hvec=solve(36,72,8.) if j==0 else (higher,hvec)
        ha=evaluate(align,hvec[:,j],higher['config']);la=evaluate(align,c,final['config'])
        ls=np.sum(ha*la)/np.sum(la**2)
        hh=evaluate(spatial,hvec[:,j],higher['config'])
        row['waveform_refinement_difference']=float(np.linalg.norm(ls*f-hh)/np.linalg.norm(hh))
        row['r_refinement_difference']=abs(r-higher['spectral_parameters'][j])
        pts=np.r_[extraction,holdout];hf=evaluate(pts,c,final['config']);nfit=len(extraction)
        primes=[]
        for p in primes_up_to(97):
            args=np.concatenate([p*pts]+[(pts+b)/p for b in range(p)])
            values,count=extend(args,c,final['config'])
            tp=values.reshape(p+1,-1).sum(axis=0)/np.sqrt(p)
            cp=float(np.sum(tp[:nfit]*hf[:nfit])/np.sum(hf[:nfit]**2))
            item=dict(prime=p,coefficient=cp,
                holdout_residual=float(np.linalg.norm(tp[nfit:]-cp*hf[nfit:])/np.linalg.norm(hf[nfit:])),
                arguments_above_ceiling=count)
            if j<5:
                oldcp=next(x['coefficient'] for x in previous_primes[j]['primes'] if x['prime']==p)
                item['difference_previous']=abs(cp-oldcp)
            primes.append(item)
        row['primes']=primes;rows.append(row)
        print(f'extended state {j+1}: r={r:.12f}, PDE={row["strong_PDE_holdout"]:.3g}, '
              f'Hecke={max(x["holdout_residual"] for x in primes):.3g}',flush=True)
    record=dict(states=rows,sensitivity=pilot,
                source_sha256=hashlib.sha256(Path('galerkin_experiment.py').read_bytes()).hexdigest(),
                frozen_eigenpairs_sha256=hashlib.sha256((out/'extended_eigenpairs.json').read_bytes()).hexdigest())
    (out/'extended_validation.json').write_text(json.dumps(record,indent=2)+'\n')
    with (out/'independent_prime_signatures.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['state','r','prime','coefficient','holdout_residual','difference_previous'])
        for s in rows:
            for p in s['primes']:w.writerow([s['index'],s['r'],p['prime'],p['coefficient'],p['holdout_residual'],p.get('difference_previous','')])
    assert max(x['strong_PDE_holdout'] for x in rows)<1e-7
    assert max(p['holdout_residual'] for x in rows for p in x['primes'])<1e-7
    assert max(x['waveform_holdout'] for x in rows[:5])<1e-7
    assert max(x['r_difference_previous'] for x in rows[:5])<1e-7


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='results_galerkin')
    main(ap.parse_args().output)
