"""Certified local Hecke observables for the isolated first odd eigenstate.

Use p<=y<=Y so every Hecke image is reduced by affine maps only. Exact
polynomial integration and a spectral projection bound give coefficient
intervals; point fitting and published coefficients do not enter the proof.
"""
import argparse,contextlib,hashlib,io,json,time
from pathlib import Path
from certify_quasimode import arb,ctx,fmpq,polynomial,Moments,fraction_of_exact_arb,outward_decimal
from certify_isolation import certify,dyadic,rounded_interval


def rectangle(p,a,b,c,d):
    """Integrate rational polynomial p with measure dx dy/y^2 on a rectangle."""
    a,b,c,d=map(fmpq,[a,b,c,d])
    if not (a<b and 0<c<d):raise ValueError('Require a nonempty rectangle at positive height.')
    ans=arb(0);xm={};ym={}
    for (i,j),coef in p.terms():
        if i not in xm:xm[i]=(b**(i+1)-a**(i+1))/(i+1)
        if j not in ym:
            ym[j]=arb(d/c).log() if j==1 else arb((d**(j-1)-c**(j-1))/(j-1))
        ans+=arb(coef*xm[i])*ym[j]
    return ans


def local_observable(u,Y,prime):
    if prime not in (2,3):raise ValueError('Only primes 2 and 3 are covered by this finite experiment.')
    if not Y>prime:raise ValueError('No trial-function mass is accessible on y>=p with this cutoff.')
    x,y=u.context().gens();p=prime
    down=u*0
    pieces=[]
    for b in range(p):
        if 2*b<p:
            xx=(x+b)/p;sign=1
        else:
            xx=1-(x+b)/p;sign=-1
        down+=sign*u.compose(xx,y/p)
        pieces.append(dict(kind='down',b=b,sign=sign,x_image=str(xx),y_image=str(y/p)))
    numerator=rectangle(u*down,0,fmpq(1,2),p,Y)
    if Y>p*p:
        for k in range(p):
            a=fmpq(k,2*p);b=fmpq(k+1,2*p)
            if k%2==0:xx=p*x-k//2;sign=1
            else:xx=(k+1)//2-p*x;sign=-1
            numerator+=sign*rectangle(u*u.compose(xx,p*y),a,b,p,Y/p)
            pieces.append(dict(kind='up',sign=sign,x_range=[str(a),str(b)],
                               y_range=[str(p),str(Y/p)],x_image=str(xx),y_image=str(p*y)))
    mass=rectangle(u*u,0,fmpq(1,2),p,Y)
    numerator/=arb(p).sqrt()
    return mass,numerator,pieces


def certify_prime(candidate_path,prime=2,precision=768,output=None):
    start=time.monotonic();ctx.prec=precision;path=Path(candidate_path)
    with contextlib.redirect_stdout(io.StringIO()):isolation=certify(path,precision)
    candidate=json.loads(path.read_bytes());u,R,mu,Y=polynomial(candidate)
    moments=Moments(Y,max(int(i) for (i,j),co in (u*u).terms()),
                    max(int(j) for (i,j),co in (u*u).terms()))
    N=moments.integrate(u*u)
    local_mass,numerator,pieces=local_observable(u,Y,prime)
    if not (N>0 and local_mass>0):raise ArithmeticError('Norm positivity was not established.')
    quotient=numerator/local_mass
    pair=isolation['angle_squared_upper_exact'];angle2=arb(fmpq(int(pair[0]),int(pair[1])))
    operator_norm=(prime+1)/arb(prime).sqrt()
    radius=2*operator_norm*(angle2*N/local_mass).sqrt()
    interval=rounded_interval(quotient-radius,quotient+radius,12)
    record=dict(status='certified Hecke eigenvalue interval for the isolated first odd eigenstate',
        prime=prime,normalization='T_p f=(f(pz)+sum_{b=0}^{p-1} f((z+b)/p))/sqrt(p)',
        candidate=str(path),candidate_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        precision_bits=precision,verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        isolation_verifier_sha256=hashlib.sha256(Path('certify_isolation.py').read_bytes()).hexdigest(),
        norm_verifier_sha256=hashlib.sha256(Path('certify_quasimode.py').read_bytes()).hexdigest(),
        isolation_certificate=isolation,integration_rectangle=['0','1/2',str(prime),str(Y)],
        affine_pieces=pieces,full_norm_squared_ball=N.str(45),local_norm_squared_ball=local_mass.str(45),
        numerator_ball=numerator.str(45),local_quotient_ball=quotient.str(45),
        norm_bound_ball=operator_norm.str(35),error_radius_upper=outward_decimal(fraction_of_exact_arb(radius.upper()),18,True),
        coefficient_interval=interval,
        interval_lower_exact=dyadic((quotient-radius).lower()),interval_upper_exact=dyadic((quotient+radius).upper()),
        radius_upper_exact=dyadic(radius.upper()),local_mass_lower_exact=dyadic(local_mass.lower()),
        scope='Partial prime signature only; other primes and other states remain uncertified.',
        seconds=time.monotonic()-start)
    if output:Path(output).write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({k:record[k] for k in ['prime','local_quotient_ball','error_radius_upper','coefficient_interval']},indent=2))
    return record


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--candidate',default='results_certification/candidate_Y5_12x30.json')
    ap.add_argument('--prime',type=int,choices=[2,3],default=2);ap.add_argument('--precision',type=int,default=768)
    ap.add_argument('--output');a=ap.parse_args()
    output=a.output or f'results_isolation/hecke_p{a.prime}.json'
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    certify_prime(a.candidate,a.prime,a.precision,output)
