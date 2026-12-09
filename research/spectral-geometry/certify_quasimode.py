"""Verify a full-domain residual enclosure with exact rational polynomials.

Trusted numeric core: python-flint 0.9.0 (FLINT/Arb), arbitrary precision ball
arithmetic. Floating construction/point quadrature is NOT used by this file.
The mathematical assumptions and scope are in certification_proof.txt.
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
from fractions import Fraction
sys.path.insert(0,str(Path(__file__).resolve().parent/'.cert-deps'))
import flint
from flint import arb,ctx,fmpq,fmpq_mpoly_ctx


def qpair(pair):return fmpq(int(pair[0]),int(pair[1]))


def qtext(value):
    q=Fraction(str(value))
    return fmpq(q.numerator,q.denominator)


def legendre(z,n):
    p=[z*0+1]
    if n>1:p.append(z)
    for k in range(1,n-1):p.append(((2*k+1)*z*p[k]-k*p[k-1])/fmpq(k+1))
    return p


def polynomial(candidate,index=0):
    pc=fmpq_mpoly_ctx.get(('x','y'),'lex');x,y=pc.gens()
    nx=candidate['nx'];ny=candidate['ny'];Y=qtext(candidate['Y']);bottom=qtext(candidate['y_basis_bottom'])
    if not (isinstance(nx,int) and isinstance(ny,int) and nx>=1 and ny>=1 and Y>1 and Y!=bottom):
        raise ValueError('Require positive integer basis sizes and rational Y>1, different from the basis origin.')
    lx=legendre(4*x-1,nx);ly=legendre((2*y-Y-bottom)/(Y-bottom),ny)
    cf=candidate['states'][index]['coefficient_rationals']
    if len(cf)!=nx*ny:raise ValueError('Coefficient count does not match the basis.')
    p=pc.constant(0)
    for i in range(nx):
        row=pc.constant(0)
        for j in range(ny):row+=qpair(cf[i*ny+j])*ly[j]
        p+=lx[i]*row
    wall=x*(fmpq(1,2)-x)*(x*x+y*y-1)*(Y-y)**2
    u=wall*p
    mu=qpair(candidate['states'][index]['mu_rational'])
    residual=-y*y*(u.derivative(0).derivative(0)+u.derivative(1).derivative(1))-mu*u
    # Exact algebraic checks of the operator-domain boundary conditions.
    assert u.subs({'x':fmpq(0)})==0
    assert u.subs({'x':fmpq(1,2)})==0
    assert u.subs({'y':Y})==0
    assert u.derivative(1).subs({'y':Y})==0
    assert u % (x*x+y*y-1)==0
    return u,residual,mu,Y


class Moments:
    """M_ij = integral_0^1/2 integral_sqrt(1-x^2)^Y x^i y^(j-2) dy dx.

    Recurrences use only rational operations, sqrt(3), pi, log and atanh.
    Hypergeometric evaluation is a separate optional formula for cross-checks.
    """
    def __init__(self,Y,maxi,maxj,method='recurrence'):
        self.Y=arb(Y);self.h=arb(fmpq(1,2));self.cos=arb(3).sqrt()/2
        self.maxi=maxi;self.maxj=maxj;self.method=method
        self.C=[arb.pi()/6,self.h]
        for j in range(2,maxj+1):
            self.C.append(self.h*self.cos**(j-1)/j+fmpq(j-1,j)*self.C[j-2])
        self.H=[self.h.atanh(),-(1-self.h**2).log()/2]
        for i in range(2,maxi+3):self.H.append(self.H[i-2]-self.h**(i-1)/(i-1))
        self.I={};self.M={}

    def circle_integral(self,i,j):
        key=(i,j)
        if key in self.I:return self.I[key]
        if self.method=='hypergeometric':
            val=self.h**(i+1)/(i+1)*arb(fmpq(1,4)).hypgeom_2f1(fmpq(1-j,2),fmpq(i+1,2),fmpq(i+3,2))
        elif i==0:val=self.C[j]
        elif i==1:val=(1-self.cos**(j+1))/(j+1)
        else:val=((i-1)*self.circle_integral(i-2,j)-self.h**(i-1)*self.cos**(j+1))/(i+j)
        self.I[key]=val;return val

    def __call__(self,i,j):
        if (i,j) in self.M:return self.M[i,j]
        simple=self.h**(i+1)/(i+1)
        if j==1:
            log_integral=simple*(1-self.h**2).log()+2*self.H[i+2]/(i+1)
            val=self.Y.log()*simple-log_integral/2
        else:val=(self.Y**(j-1)*simple-self.circle_integral(i,j))/(j-1)
        self.M[i,j]=val;return val

    def integrate(self,p):
        ans=arb(0)
        for (i,j),coef in p.terms():ans+=arb(coef)*self(int(i),int(j))
        return ans


def fraction_of_exact_arb(x):
    man,exp=x.man_exp();man=int(man);exp=int(exp)
    return Fraction(man*2**exp,1) if exp>=0 else Fraction(man,2**(-exp))


def outward_decimal(q,digits,upper=False):
    scale=10**digits;num=q.numerator*scale;den=q.denominator
    integer=-((-num)//den) if upper else num//den
    sign='-' if integer<0 else '';integer=abs(integer)
    return f'{sign}{integer//scale}.{integer%scale:0{digits}d}'


def verify(path,precision=768,method='recurrence',index=0,output=None):
    start=time.monotonic();ctx.prec=precision
    source=Path(path).read_bytes();candidate=json.loads(source)
    u,res,mu,Y=polynomial(candidate,index);uu=u*u;rr=res*res
    max_i=max(int(i) for p in (uu,rr) for (i,j),c in p.terms())
    max_j=max(int(j) for p in (uu,rr) for (i,j),c in p.terms())
    moments=Moments(Y,max_i,max_j,method)
    n2=moments.integrate(uu);r2=moments.integrate(rr)
    if not (n2.is_finite() and r2.is_finite() and n2>0 and r2>=0):raise ArithmeticError(f'Insufficient precision or invalid norms: N={n2}, R={r2}')
    radius=(r2/n2).sqrt().upper()
    center=Fraction(int(mu.p),int(mu.q));eps=fraction_of_exact_arb(radius)
    nlower=fraction_of_exact_arb(n2.lower());rupper=fraction_of_exact_arb(r2.upper())
    if eps*eps*nlower<rupper:
        # Use independently rounded extreme endpoints if dependency/rounding
        # in the interval expression made the first upper endpoint too small.
        radius=(r2.upper()/n2.lower()).sqrt().upper()
        eps=fraction_of_exact_arb(radius)
    if not (eps*eps*nlower>=rupper):raise ArithmeticError('Exact rational radius check failed.')
    lower=center-eps;upper=center+eps
    if lower<=Fraction(1,4):raise ArithmeticError('This output format requires the full lambda enclosure above 1/4.')
    lambda_interval=[outward_decimal(lower,12),outward_decimal(upper,12,True)]
    rlo=(arb(fmpq(lower.numerator,lower.denominator))-arb(fmpq(1,4))).sqrt().lower()
    rhi=(arb(fmpq(upper.numerator,upper.denominator))-arb(fmpq(1,4))).sqrt().upper()
    r_interval=[outward_decimal(fraction_of_exact_arb(rlo),12),outward_decimal(fraction_of_exact_arb(rhi),12,True)]
    record=dict(status='verified residual-based existence enclosure',
        scope='At least one eigenvalue; no ordering, uniqueness, completeness, or Hecke certificate.',
        candidate=str(path),candidate_sha256=hashlib.sha256(source).hexdigest(),
        verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        precision_bits=precision,moment_method=method,python_flint=flint.__version__,
        state_index_in_candidate=index,mu_rational=str(mu),Y=str(Y),
        domain='0<x<1/2, y>sqrt(1-x^2); Dirichlet physical boundaries',
        operator='-y^2 (d_x^2+d_y^2), measure dx dy/y^2; Friedrichs realization',
        norm_squared_ball=n2.str(40),residual_norm_squared_ball=r2.str(40),
        radius_upper_decimal=outward_decimal(eps,18,True),
        radius_exact_dyadic=[str(eps.numerator),str(eps.denominator)],
        norm_squared_lower_exact=[str(nlower.numerator),str(nlower.denominator)],
        residual_squared_upper_exact=[str(rupper.numerator),str(rupper.denominator)],
        lambda_interval=lambda_interval,r_interval=r_interval,
        polynomial_terms=len(u),residual_terms=len(res),
        maximum_moment_indices=[max_i,max_j],seconds=time.monotonic()-start)
    if output:Path(output).write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({k:record[k] for k in ['precision_bits','moment_method','norm_squared_ball','residual_norm_squared_ball','radius_upper_decimal','lambda_interval','r_interval','seconds']},indent=2),flush=True)
    return record


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('candidate');ap.add_argument('--precision',type=int,default=768)
    ap.add_argument('--method',choices=['recurrence','hypergeometric'],default='recurrence');ap.add_argument('--index',type=int,default=0)
    ap.add_argument('--output',default='results_certification/certificate.json')
    a=ap.parse_args();verify(a.candidate,a.precision,a.method,a.index,a.output)
