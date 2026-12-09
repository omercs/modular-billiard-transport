"""Check independent experiment's numerical claims, not mathematical certification."""
import hashlib,json
from pathlib import Path
import numpy as np
import mpmath as mp
from galerkin_experiment import evaluate,laplacian


def main():
    out=Path('results_galerkin')
    v=json.loads((out/'extended_validation.json').read_text())
    source=hashlib.sha256(Path('galerkin_experiment.py').read_bytes()).hexdigest()
    assert source==v['source_sha256']
    assert v['frozen_eigenpairs_sha256']==hashlib.sha256((out/'extended_eigenpairs.json').read_bytes()).hexdigest()
    assert len(v['states'])==6
    assert max(s['strong_PDE_holdout'] for s in v['states'])<1e-7
    assert max(p['holdout_residual'] for s in v['states'] for p in s['primes'])<1e-7
    assert max(s['r_difference_previous'] for s in v['states'][:5])<1e-7
    assert max(s['waveform_holdout'] for s in v['states'][:5])<1e-7
    # Test the strong derivative implementation independently by finite
    # differencing a low-degree random trial function, at fixed physical x,y.
    rng=np.random.default_rng(81261);coeff=rng.normal(size=12)
    config=dict(nx=3,nt=4,ceiling=6.)
    z=np.array([.12+1.2j,.27+1.7j,.43+2.1j]);step=2e-4
    f=evaluate(z,coeff,config)
    second=[]
    for direction in [1.,1j]:
        second.append((-evaluate(z+2*step*direction,coeff,config)+16*evaluate(z+step*direction,coeff,config)
              -30*f+16*evaluate(z-step*direction,coeff,config)-evaluate(z-2*step*direction,coeff,config))/(12*step**2))
    fd=-z.imag**2*(second[0]+second[1]);exact=laplacian(z,coeff,config)
    derivative_error=float(np.linalg.norm(fd-exact)/np.linalg.norm(exact))
    assert derivative_error<1e-6
    reference=json.loads(Path('provenance/sixth_state_reference.json').read_text())
    s=v['states'][5];mp.mp.dps=40
    difference=str(abs(mp.mpf(s['r'])-mp.mpf(reference['r'])))
    errors=[]
    for p,val in reference['prime_coefficients'].items():
        estimate=next(t['coefficient'] for t in s['primes'] if t['prime']==int(p))
        errors.append(dict(prime=int(p),absolute_error=abs(estimate-val)))
    assert max(e['absolute_error'] for e in errors)<1e-8
    control=json.loads((out/'cutoff_control.json').read_text())['records']
    assert control[1]['strong_PDE_holdout']<control[0]['strong_PDE_holdout']/10
    assert .8<control[1]['max_hecke_holdout']/control[0]['max_hecke_holdout']<1.2
    assert control[3]['max_hecke_holdout']<control[1]['max_hecke_holdout']/1000
    result=dict(status='numerical checks passed; no rigorous certificate',
        strong_derivative_finite_difference_error=derivative_error,
        sixth_reference_r_error=difference,sixth_reference_coefficient_errors=errors,
        states=6,prime_signatures=150)
    (out/'acceptance.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
