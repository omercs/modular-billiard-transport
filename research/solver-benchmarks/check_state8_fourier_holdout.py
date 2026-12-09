"""Post-certification checks at extra boundary points with published coefficient balls."""
import json
from fractions import Fraction as F
from pathlib import Path
from flint import acb,arb,ctx,fmpq
from state8_fourier_interval import bounds,real


def check():
    root=Path(__file__).resolve().parent
    source=root/'reference_comparison/lmfdb_1.0.1.11.1.txt'
    data=json.loads(next(s for s in source.read_text().splitlines() if s.startswith('{')))
    assert data['maass_label']=='1.0.1.11.1' and data['symmetry']==1
    ctx.prec=512
    r=arb(data['spectral_parameter'])
    dr=arb(data['spectral_error'])
    results=[]
    modes=24
    for x in [F(2,17),F(7,19),F(29,61)]:
        xx=real(x)
        y=(1-xx**2).sqrt()
        scale=2*arb.pi()*y
        q=(-scale).exp()
        assert scale>5 and 4*q<1
        residual=arb(0)
        for n in range(1,modes+1):
            a=arb(data['coefficients'][n-1])+arb(0,arb(data['coefficient_errors'][n-1]))
            k=acb(scale*n).bessel_k(acb(0,r))
            assert k.is_finite() and k.imag.contains(0)
            kernel=(2*n*xx).sin_pi()*(k.real+arb(0,2*q**n*dr))
            residual+=a*kernel
            if n==5:
                displaced=kernel*arb(fmpq(1,10**6))
        tail=(modes+1)**2*q**(modes+1)/(1-4*q)
        residual+=arb(0,tail)
        assert residual.contains(0) and not (residual+displaced).contains(0)
        results.append(dict(x=str(x),residual_interval=list(map(str,bounds(residual))),
                            displaced_excludes_zero=True))
    return results


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    output=Path(__file__).resolve().parent/'results_state8_head_to_head/public_arc_holdout.json'
    output.write_text(json.dumps(check(),indent=2)+'\n')
    print('Three off-grid reference intervals contain zero; all three displacements rejected.')
