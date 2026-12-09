"""Cross-check the isolated state and its first two certified Hecke values."""
import argparse,contextlib,hashlib,io,json
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy.special import roots_legendre
from certify_quasimode import arb,ctx,fmpq,Moments,polynomial
from certify_isolation import certify,comparison
from certify_hecke import certify_prime,rectangle,local_observable
from polynomial_quasimode import components
from maass_experiment import pullback


def qpair(pair):return Fraction(int(pair[0]),int(pair[1]))


def ball(text):return arb(text.strip('[]'))


def main(directory):
    out=Path(directory);iso=json.loads((out/'isolation.json').read_text())
    path=Path(iso['candidate']);candidate=json.loads(path.read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==iso['candidate_sha256']
    assert hashlib.sha256(Path('certify_isolation.py').read_bytes()).hexdigest()==iso['verifier_sha256']
    repeated=[]
    for precision in [512,1024]:
        with contextlib.redirect_stdout(io.StringIO()):
            other=certify(path,precision,out/f'isolation_{precision}.json')
        assert other['lambda_interval']==iso['lambda_interval']
        assert other['r_interval']==iso['r_interval']
        repeated.append(dict(precision=precision,lambda_and_r_intervals_identical=True))
    low,high=map(Fraction,iso['lambda_interval'])
    assert low<=qpair(iso['lambda_lower_exact'])<=qpair(iso['lambda_upper_exact'])<=high
    rlow,rhigh=map(Fraction,iso['r_interval'])
    assert rlow**2<=qpair(iso['lambda_lower_exact'])-Fraction(1,4)
    assert rhigh**2>=qpair(iso['lambda_upper_exact'])-Fraction(1,4)
    oldhi=Fraction(iso['existence_certificate']['lambda_interval'][1])
    assert oldhi<Fraction(iso['coarse_rational_lower_bound'])

    ctx.prec=768;u,R,mu,Y=polynomial(candidate);x,y=u.context().gens()
    m=Moments(Y,32,72,'hypergeometric');N=m.integrate(u*u)
    # Independent energy expression (first derivatives only) checks the
    # integration-by-parts identity used to form the Rayleigh quotient.
    energy=m.integrate(y*y*(u.derivative(0)**2+u.derivative(1)**2))
    rho=arb(mu)+m.integrate(u*R)/N
    assert (energy/N).overlaps(rho)
    assert rho.overlaps(ball(iso['rayleigh_quotient_ball']))
    var=m.integrate(R*R)/N-(m.integrate(u*R)/N)**2
    assert var.overlaps(ball(iso['variance_ball']))

    coeff=np.array(candidate['states'][0]['coefficients']);nx=candidate['nx'];ny=candidate['ny']
    def original(points):
        result=np.zeros(len(points));inside=points.imag<=float(Y)
        z=points[inside]
        basis=components(z.real,z.imag,nx,ny,float(Y))[0]
        result[inside]=np.einsum('qi,i->q',basis,coeff,optimize=False)
        return result
    def extend(points):
        z=pullback(points)
        return np.sign(z.real)*original(np.abs(z.real)+1j*z.imag)
    def tp(points,p):
        arguments=np.concatenate([p*points]+[(points+b)/p for b in range(p)])
        return extend(arguments).reshape(p+1,len(points)).sum(axis=0)/np.sqrt(p)

    prime_checks=[]
    for prime in [2,3]:
        record=json.loads((out/f'hecke_p{prime}.json').read_text())
        assert record['candidate_sha256']==iso['candidate_sha256']
        assert record['verifier_sha256']==hashlib.sha256(Path('certify_hecke.py').read_bytes()).hexdigest()
        for precision in [512,1024]:
            with contextlib.redirect_stdout(io.StringIO()):
                other=certify_prime(path,prime,precision,out/f'hecke_p{prime}_{precision}.json')
            assert other['coefficient_interval']==record['coefficient_interval']
        ctx.prec=768
        mass,num,pieces=local_observable(u,Y,prime)
        # Same exact integral computed as four subrectangles checks additivity
        # and the logarithmic moment branch at a different set of endpoints.
        mid=fmpq(prime+5,2)
        split=sum(rectangle(u*u,a,b,c,d) for a,b in [(0,fmpq(1,4)),(fmpq(1,4),fmpq(1,2))]
                  for c,d in [(fmpq(prime),mid),(mid,Y)])
        assert split.overlaps(mass)
        # New Gaussian grids and the earlier general modular reducer, using
        # the unexpanded Legendre evaluator, not exact polynomial composition.
        sx,wx=roots_legendre(61);sy,wy=roots_legendre(103)
        xedges=[0.,.25,.5] if prime==2 else [0.,.5]
        yedges=[2.,2.5,5.] if prime==2 else [3.,5.]
        numerical_mass=0.;numerical_num=0.
        for a,b in zip(xedges[:-1],xedges[1:]):
            for c,d in zip(yedges[:-1],yedges[1:]):
                xx=(a+b)/2+(b-a)/2*sx[:,None]
                yy=(c+d)/2+(d-c)/2*sy[None,:]
                z=(xx+1j*yy).ravel()
                weights=(wx[:,None]*wy[None,:]*(b-a)*(d-c)/4/yy**2).ravel()
                values=original(z);transformed=tp(z,prime)
                numerical_mass+=float(np.sum(weights*values**2))
                numerical_num+=float(np.sum(weights*values*transformed))
        numerical_q=numerical_num/numerical_mass
        exact_q=float(num/mass)
        assert abs(numerical_q-exact_q)<1e-7
        relative_mass_error=abs(numerical_mass-float(mass))/float(mass)
        assert relative_mass_error<1e-7
        lower,upper=map(Fraction,record['coefficient_interval'])
        assert lower<=qpair(record['interval_lower_exact'])
        assert upper>=qpair(record['interval_upper_exact'])
        assert upper<0
        # A normalization mistake should be visible, not hidden by the bound.
        wrong_normalization=numerical_q*np.sqrt(prime)
        assert not float(lower)<=wrong_normalization<=float(upper)
        prime_checks.append(dict(prime=prime,all_three_precisions_agree=True,
            split_rectangle_agreement=True,numerical_quotient=numerical_q,
            quotient_difference=abs(numerical_q-exact_q),relative_mass_error=relative_mass_error,
            quadrature_orders=[61,103],modular_reducer='maass_experiment.pullback',
            sign_certified_negative=True,missing_sqrt_p_normalization_detected=True))

    # A valid comparison that is too weak must not be called an isolation.
    weak,_=comparison(fmpq(1))
    assert weak<arb(fmpq(oldhi.numerator,oldhi.denominator))
    try:local_observable(u,Y,5)
    except ValueError as exc:unsupported=str(exc)
    else:raise AssertionError('Unimplemented high-prime route was unexpectedly accepted.')
    # External-to-this-construction numerical comparison, only after all proof
    # outputs are frozen. It supplies no input to either certificate.
    old=json.loads(Path('results/operator_prime_signatures.json').read_text())['states'][0]
    posthoc=[]
    for check in prime_checks:
        p=check['prime'];a=next(v['coefficient'] for v in old['primes'] if v['prime']==p)
        rec=json.loads((out/f'hecke_p{p}.json').read_text());lo,hi=map(float,rec['coefficient_interval'])
        assert lo<a<hi
        posthoc.append(dict(prime=p,previous_numerical_coefficient=a,inside_certificate=True))
    record=dict(status='all checks passed',precision_checks=repeated,
        coarse_rational_bound_also_isolates=True,rayleigh_energy_identity_checked=True,
        alternative_moment_formula_checked=True,prime_checks=prime_checks,
        weak_comparison_cut_does_not_isolate=True,unsupported_prime_refusal=unsupported,
        posthoc_numerical_comparison=posthoc,
        scope='Corroborating implementation tests, not an independent formal proof.')
    (out/'validation.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='results_isolation')
    main(ap.parse_args().output)
