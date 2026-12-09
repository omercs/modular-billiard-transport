"""Isolate the first odd Dirichlet eigenvalue using a strip comparison.

Proof: isolation_proof.txt. No reference spectra or Hecke data are read.
"""
import argparse,contextlib,hashlib,io,json,math,time
from fractions import Fraction
from pathlib import Path
from certify_quasimode import (arb,ctx,fmpq,polynomial,Moments,verify,
    fraction_of_exact_arb,outward_decimal)


def dyadic(value):
    q=fraction_of_exact_arb(value)
    return [str(q.numerator),str(q.denominator)]


def rounded_interval(lower,upper,digits=15):
    return [outward_decimal(fraction_of_exact_arb(lower.lower()),digits),
            outward_decimal(fraction_of_exact_arb(upper.upper()),digits,True)]


def comparison(L):
    pi=arb.pi();L=arb(L)
    core=arb(fmpq(1,4))+3*pi*pi+(3*pi/(2*L))**2
    tail=arb(fmpq(1,4))+3*pi*pi*(2*L).exp()
    higher=arb(fmpq(1,4))+12*pi*pi
    lower=min(core.lower(),tail.lower(),higher.lower())
    return lower,dict(core_second=core.str(40),tail_threshold=tail.str(40),
        higher_horizontal_threshold=higher.str(40),lower_exact=dyadic(lower))


def certify(candidate_path,precision=768,output=None):
    start=time.monotonic();ctx.prec=precision;path=Path(candidate_path)
    with contextlib.redirect_stdout(io.StringIO()):existence=verify(path,precision)
    source=path.read_bytes();candidate=json.loads(source)
    u,R,mu,Y=polynomial(candidate)
    nmax=max(int(i) for p in (u*u,u*R,R*R) for (i,j),co in p.terms())
    jmax=max(int(j) for p in (u*u,u*R,R*R) for (i,j),co in p.terms())
    moments=Moments(Y,nmax,jmax)
    N=moments.integrate(u*u);UR=moments.integrate(u*R);E=moments.integrate(R*R)
    rho=arb(mu)+UR/N;variance=E/N-(UR/N)**2
    B,comparison_record=comparison(fmpq(7,12))
    # Parse the decimal endpoint exactly, not through a binary float.
    q=Fraction(existence['lambda_interval'][1]);exist_hi=arb(fmpq(q.numerator,q.denominator))
    if not (N>0 and variance>=0 and exist_hi<B and rho<B):
        raise ArithmeticError('Existence, positivity or separation condition failed.')
    lower=rho-variance/(B-rho)
    upper=rho
    l_interval=rounded_interval(lower,upper)
    r_interval=rounded_interval((lower-arb(fmpq(1,4))).sqrt(),
                               (upper-arb(fmpq(1,4))).sqrt())
    angle_squared=variance/(B-rho)**2
    # A second, deliberately weaker cut, plus purely rational lower estimates.
    alt,alt_record=comparison(fmpq(3,5))
    pi_lower=fmpq(157,50)
    if not arb.pi()>arb(pi_lower):raise ArithmeticError('Pi lower estimate failed.')
    exp_lower=sum((fmpq(6,5)**k)/fmpq(math.factorial(k)) for k in range(6))
    rational_bounds=[fmpq(1,4)+fmpq(37,4)*pi_lower**2,
        fmpq(1,4)+3*pi_lower**2*exp_lower,fmpq(1,4)+12*pi_lower**2]
    simple=min(rational_bounds)
    if not exist_hi<arb(simple):raise ArithmeticError('Independent coarse counting bound failed.')
    record=dict(status='isolated simple lowest eigenvalue in the odd Dirichlet sector',
        multiplicity_in_original_interval=1,ordinal_index_in_odd_dirichlet_sector=1,
        scope='Other intervals and the even sector are not counted or isolated.',
        candidate=str(path),candidate_sha256=hashlib.sha256(source).hexdigest(),
        verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        norm_verifier_sha256=hashlib.sha256(Path('certify_quasimode.py').read_bytes()).hexdigest(),
        precision_bits=precision,existence_certificate=existence,
        strip_comparison=comparison_record,alternate_cut_comparison=alt_record,
        coarse_rational_lower_bound=str(simple),coarse_rational_components=list(map(str,rational_bounds)),
        rayleigh_quotient_ball=rho.str(60),variance_ball=variance.str(60),
        lambda_interval=l_interval,r_interval=r_interval,
        second_eigenvalue_lower_decimal=outward_decimal(fraction_of_exact_arb(B),15),
        rayleigh_gap_lower_exact=dyadic((B-rho).lower()),
        angle_squared_upper_exact=dyadic(angle_squared.upper()),
        angle_upper_decimal=outward_decimal(fraction_of_exact_arb(angle_squared.sqrt().upper()),18,True),
        lambda_lower_exact=dyadic(lower.lower()),lambda_upper_exact=dyadic(upper.upper()),
        seconds=time.monotonic()-start)
    if output:Path(output).write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({key:record[key] for key in ['status','second_eigenvalue_lower_decimal',
        'coarse_rational_lower_bound','lambda_interval','r_interval','angle_upper_decimal']},indent=2))
    return record


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--candidate',default='results_certification/candidate_Y5_12x30.json')
    ap.add_argument('--precision',type=int,default=768);ap.add_argument('--output',default='results_isolation/isolation.json')
    a=ap.parse_args();Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    certify(a.candidate,a.precision,a.output)
