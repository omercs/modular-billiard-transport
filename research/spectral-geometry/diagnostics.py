"""Numerical limitations and post-hoc reference comparisons, no fitting to data."""
import argparse
import json
from pathlib import Path
import mpmath as mp
import numpy as np
from maass_experiment import Basis, KQuadrature, matvec, relative, write_json


def main(output):
    out=Path(output); rows=[]
    mp.mp.dps=40
    for r in [4.,9.533,12.173,16.644,18.]:
        xs=np.array([.9,1.7,4.,8.,16.,25.,40.,65.])
        vals=KQuadrature(xs,320)(r)
        ref=np.array([float(mp.re(mp.besselk(1j*r,float(x)))*mp.exp(mp.pi*r/2)) for x in xs])
        for x,a,b in zip(xs,vals,ref):
            rows.append(dict(r=r,x=x,absolute_error=abs(a-b),relative_error=abs(a-b)/max(abs(b),1e-300),value=b))
    # Deliberately too few constraints, at r=8 chosen without a reference value.
    rng=np.random.default_rng(9354);r=8.;n=16
    train=rng.uniform(.02,.47,15)+1j*rng.uniform(.22,.45,15)
    b=Basis(train,n,320)(r);p=Basis(-1/train,n,320)(r);a=b-p
    sc=np.linalg.norm(a[:,1:],axis=0)
    u=np.linalg.solve(a[:,1:]/sc,-a[:,0]);c=np.r_[1.,u/sc]
    z=rng.uniform(-.47,.47,100)+1j*rng.uniform(.4,1.4,100)
    spurious=dict(r=r,n=n,training_points=15,seed=9354,
        training_residual=relative(matvec(b,c),matvec(p,c)),
        holdout_residual=relative(matvec(Basis(z,n,360)(r),c),matvec(Basis(-1/z,n,360)(r),c)),
        max_abs_coefficient=max(abs(c)),condition=np.linalg.cond(a[:,1:]/sc))
    frozen=json.loads((out/'constructed_states.json').read_text())['states']
    signatures=json.loads((out/'operator_prime_signatures.json').read_text())['states']
    refs=json.loads(Path('provenance/posthoc_references.json').read_text())
    comparisons=[]
    for s,sig,ref in zip(frozen,signatures,refs['states']):
        byp={x['prime']:x for x in sig['primes']}
        errors=[]
        for p,cp in ref['prime_coefficients'].items():
            p=int(p); errors.append(dict(prime=p,operator_error=abs(byp[p]['coefficient']-cp),raw_error=abs(s['coefficients'][p-1]-cp)))
        comparisons.append(dict(index=ref['index'],source=ref['source'],reference_r=ref['r'],
             r_absolute_error=str(abs(mp.mpf(s['r'])-mp.mpf(ref['r']))),coefficient_errors=errors,
             comparison_precision_note=ref.get('note','Reference spectral decimal shown to 31+ digits; coefficients rounded to 8 decimals.')))
    result=dict(bessel_checks=rows,undersampled_counterexample=spurious,posthoc_comparisons=comparisons)
    write_json(out/'diagnostics.json',result)
    assert max(t['absolute_error'] for t in rows)<1e-9
    assert spurious['training_residual']<1e-8 and spurious['holdout_residual']>.1
    for comparison in comparisons:
        for t in comparison['coefficient_errors']: assert t['operator_error']<1e-8
    print('Independent kernel, undersampling and post-hoc comparison checks complete.')
    print(json.dumps(spurious,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='results')
    main(ap.parse_args().output)
