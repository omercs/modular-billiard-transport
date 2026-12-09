"""Cross-check inversion-branch certificates and their propagated uncertainty."""
import argparse,contextlib,hashlib,io,json
from fractions import Fraction
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import legval2d
from scipy.special import roots_legendre
from certify_quasimode import arb,ctx,qtext
from flint import acb
from certify_inversion import main as certify,BOXES,center_word,prove_word,coords
from maass_experiment import pullback


def frac(pair):return Fraction(int(pair[0]),int(pair[1]))
def ball(s):return arb(s.strip('[]'))


def main(output):
    out=Path(output);candidate_path=Path('results_certification/candidate_Y5_12x30.json')
    candidate=json.loads(candidate_path.read_text())
    c=np.array(candidate['states'][0]['coefficients']).reshape(candidate['nx'],candidate['ny'])
    Y=float(candidate['Y']);bottom=float(Fraction(candidate['y_basis_bottom']))
    def original(z):
        values=np.zeros(len(z));mask=z.imag<=Y;x=z.real[mask];y=z.imag[mask]
        pp=legval2d(4*x-1,(2*y-Y-bottom)/(Y-bottom),c)
        values[mask]=x*(.5-x)*(x*x+y*y-1)*(Y-y)**2*pp
        return values
    def extension(z):
        reduced=pullback(z)
        return np.sign(reduced.real)*original(np.abs(reduced.real)+1j*reduced.imag)
    results=[];points={};rng=np.random.default_rng(2026112901)
    for p in [2,3,5]:
        path=out/f'prime_{p}.json';r=json.loads(path.read_text())
        assert r['candidate_sha256']==hashlib.sha256(candidate_path.read_bytes()).hexdigest()
        assert r['verifier_sha256']==hashlib.sha256(Path('certify_inversion.py').read_bytes()).hexdigest()
        for precision,order in [(384,'y'),(192,'x')]:
            with contextlib.redirect_stdout(io.StringIO()):
                alternate=certify(p,out/f'check_{precision}_{order}',precision,'1e-20',order)
            assert alternate['coefficient_interval']==r['coefficient_interval']
            assert ball(alternate['quotient_ball']).overlaps(ball(r['quotient_ball']))
        ctx.prec=768
        for branch in r['branches']:
            prove_word(tuple(branch['initial']),r['box'],tuple(branch['matrix']),branch['sign'],
                       branch['word'],arb(5),subdivisions=16)
        lo,hi=map(Fraction,r['coefficient_interval']);qlo=frac(r['quotient_lower_exact'])
        qhi=frac(r['quotient_upper_exact']);radius=frac(r['projection_error_radius_upper_exact'])
        assert lo<=qlo-radius and hi>=qhi+radius
        assert lo<=frac(r['coefficient_lower_exact']) and hi>=frac(r['coefficient_upper_exact'])
        a,b,c0,d=map(lambda s:float(Fraction(s)),r['box'])
        sx,wx=roots_legendre(49);sy,wy=roots_legendre(79)
        xx=(a+b)/2+(b-a)/2*sx[:,None];yy=(c0+d)/2+(d-c0)/2*sy[None,:]
        z=(xx+1j*yy).ravel();weight=(wx[:,None]*wy[None,:]*(b-a)*(d-c0)/4/yy**2).ravel()
        f=original(z);args=np.concatenate([p*z]+[(z+j)/p for j in range(p)])
        tp=extension(args).reshape(p+1,len(z)).sum(axis=0)/np.sqrt(p)
        mass=float(np.sum(weight*f*f));q=float(np.sum(weight*f*tp)/mass)
        assert abs(q-float(ball(r['quotient_ball'])))<1e-10
        mass_error=abs(mass-float(ball(r['local_mass_ball'])))/mass
        assert mass_error<1e-10
        # New random point checks compare the certified fixed matrices to the
        # earlier general S/T reduction algorithm, branch by branch.
        test=rng.uniform(a,b,128)+1j*rng.uniform(c0,d,128);points[f'p{p}']=test
        maximum_branch_error=0.
        for branch in r['branches']:
            mat=branch['matrix'];xx1,yy1=coords(mat,test.real,test.imag)
            value=branch['sign']*original(branch['sign']*xx1+1j*yy1)
            aa,bb,cc,dd=branch['initial'];transformed=(aa*test+bb)/(cc*test+dd)
            other=extension(transformed)
            maximum_branch_error=max(maximum_branch_error,float(np.max(abs(value-other))))
        assert maximum_branch_error<1e-9
        assert not float(lo)<=q*np.sqrt(p)<=float(hi)
        entry=dict(prime=p,all_reported_intervals_identical=True,reverse_order_ball_overlap=True,
            geometry_subdivision_recheck=16,quadrature_orders=[49,79],
            independent_quotient=q,quotient_difference=abs(q-float(ball(r['quotient_ball']))),
            mass_relative_difference=mass_error,random_branch_points=128,
            maximum_branch_difference=maximum_branch_error,normalization_error_detected=True,
            outward_rational_endpoint_checks=True)
        if p in [2,3]:
            old=json.loads(Path(f'results_isolation/hecke_p{p}.json').read_text())
            oldlo,oldhi=map(Fraction,old['coefficient_interval'])
            assert oldlo<lo<hi<oldhi
            entry['interval_width_improvement']=float((oldhi-oldlo)/(hi-lo))
        results.append(entry)
    np.savez(out/'independent_points.npz',**points)

    rejected=[]
    for box,initial in [(['1/5','6/25','6/5','31/25'],(5,0,0,1)),
                         (['41/200','6/25','6/5','31/25'],(1,2,0,5))]:
        mat,sign,steps=center_word(initial,box)
        try:prove_word(initial,box,mat,sign,steps,arb(5))
        except ArithmeticError as exc:rejected.append(dict(box=box,initial=initial,refusal=str(exc)))
        else:raise AssertionError('A deliberately ambiguous branch was not refused.')
    pole_x,pole_y=coords((0,-1,1,0),acb(0,1),acb(1))
    assert not pole_x.is_finite() and not pole_y.is_finite()
    # Comparisons with earlier numerical signatures happen only after the
    # complete certificates have been saved and checked.
    old=json.loads(Path('results/operator_prime_signatures.json').read_text())['states'][0]
    posthoc=[]
    for p in [2,3,5]:
        value=next(v['coefficient'] for v in old['primes'] if v['prime']==p)
        r=json.loads((out/f'prime_{p}.json').read_text());lo,hi=map(float,r['coefficient_interval'])
        assert lo<value<hi
        posthoc.append(dict(prime=p,previous_numerical_value=value,inside_interval=True))
    record=dict(status='all checks passed',scope='Implementation corroboration, not an independent formal proof.',
        prime_checks=results,rejected_geometric_controls=rejected,complex_pole_returned_nonfinite=True,
        posthoc_numerical_comparison=posthoc)
    (out/'validation.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='results_inversion')
    main(ap.parse_args().output)
