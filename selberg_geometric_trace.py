"""Level-one odd Selberg heat trace at time 1/4, from geometry alone."""
import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

from certify_quasimode import arb,ctx,fmpq
from certify_isolation import dyadic
from flint import acb,fmpz


def factors(n):
    return [(int(p),e) for p,e in fmpz(n).factor()]


def discriminant_parts(D):
    squarefree=(-1 if D<0 else 1)*math.prod(p for p,e in factors(abs(D)) if e%2)
    d=squarefree if squarefree%4==1 else 4*squarefree
    ell=math.isqrt(D//d)
    assert D==d*ell**2 and abs(d)>1
    return d,ell


def character(d,a):
    """Kronecker (d/a) for positive a."""
    twos=(a & -a).bit_length()-1
    odd=a>>twos
    at_two=0 if d%2==0 else (1 if d%8 in (1,7) else -1)
    return int(fmpz(d).jacobi(odd))*at_two**twos


@lru_cache(None)
def primitive_L(d):
    m=abs(d)
    if d<0:
        return -arb.pi()*sum(a*character(d,a) for a in range(1,m))/(m*arb(m).sqrt())
    total=arb(0)
    for a in range(1,(m+1)//2):
        chi=character(d,a)
        if chi:
            total+=chi*(2*(arb(a)/m).sin_pi()).log()
    return -2*total/arb(m).sqrt()


def L_value(D):
    d,ell=discriminant_parts(D)
    correction=math.prod(1+(p-character(d,p))*((p**e-1)//(p-1)) for p,e in factors(ell))
    value=primitive_L(d)*fmpq(correction,ell)
    assert value>0
    return value


def encode(value):
    return dict(lower=dyadic(value.lower()),upper=dyadic(value.upper()),display=value.str(30))


def integrate(f,start,end):
    val=acb.integral(lambda z,analytic:f(z),acb(start),acb(end),abs_tol=arb('1e-34'),
                     rel_tol=arb('1e-34'),eval_limit=20000)
    if not val.is_finite() or not val.imag.contains(0):
        raise ArithmeticError('Nonfinite integral or unexpected imaginary component')
    return val.real


def trace(m,T,R,denominator=4):
    assert denominator in (4,16,20)
    tau=arb(1)/denominator
    alpha=arb(denominator)/4
    pi=arb.pi()
    g0=(-tau/4).exp()/(4*pi*tau).sqrt()
    def G(u):
        return g0*(-alpha*u*u).exp()
    terms={}
    disk=[]
    for n in (m,-m):
        sign=1 if n>0 else -1
        hyp=arb(0)
        ellip=arb(0)
        for t in range(T):
            D=t*t-4*n
            if D>=0 and math.isqrt(D)**2==D:
                continue
            L=L_value(D)
            mult=1 if t==0 else 2
            if D>0:
                u=2*((t+arb(D).sqrt())/(2*arb(m).sqrt())).log()
                v=L*G(u)
                hyp+=mult*v
            else:
                h=arb(-D)/(4*m)
                v=L*h.sqrt()/pi*integrate(lambda z:G(z)*(z/2).cosh()/((z/2).sinh()**2+h),0,R)
                ellip+=mult*v
            disk.append(dict(n=n,t=t,D=D,multiplicity=mult,L=encode(L),contribution=encode(mult*v)))
        terms[f'hyperbolic_{n}']=hyp
        terms[f'elliptic_{n}']=ellip
        divlog=arb(0)
        divint=arb(0)
        for a in range(1,m+1):
            if m%a:
                continue
            d=n//a
            if a==d:
                continue
            k=abs(a-d)
            # Product over a complete residue system including zero.
            eta=math.prod(math.gcd(i,k) for i in range(k))
            ratio=arb(a)/abs(d)
            l=abs(ratio.log())
            divlog+=G(l)*(pi.log()+arb(k).log()-arb(eta).log()/k)
            A=abs(ratio.sqrt()-sign/ratio.sqrt())
            def split(z):
                y=(z/2).exp()
                return G(z)*(y+sign/y)/(y-sign/y+A)
            divint+=integrate(split,l,R)/2
        terms[f'divisor_log_{n}']=divlog
        terms[f'divisor_integral_{n}']=divint
        square=arb(0)
        if n==1:
            # sinhc(u/2) = sinc(i*u/2), with a removable singularity at zero.
            def square_integral(z):
                s=(acb(0,1)*z/2).sinc()
                return alpha*G(z)*(2/(3*s)+2*z*s.log(analytic=True))
            square=g0*((pi/2).log()+(arb.const_euler()-alpha.log())/2)+integrate(square_integral,0,R)
        terms[f'square_{n}']=square
    plus=sum(v for k,v in terms.items() if k.rsplit('_',1)[1]==str(m))
    minus=sum(v for k,v in terms.items() if k.rsplit('_',1)[1]==str(-m))
    finite=(plus-minus)/2
    A=(arb(9)*T/(10*arb(m).sqrt())).log()
    ratio=4*(-8*alpha*A*arb(2).log()).exp()
    assert T>=20 and T*T>=40*m and R>=10 and A>0 and ratio<1
    # Bound includes both signs of trace index t, and is valid for each n.
    hyper_tail=12*g0*arb(2).sqrt()*T*T*(-4*alpha*A*A).exp()/(1-ratio)
    integral_tail=1000*arb(R*R+2*R+3)*(-alpha*R*R).exp()
    tail=(hyper_tail+integral_tail).upper()
    result=finite+arb(0,tail)
    return dict(m=m,tau=f'1/{denominator}',trace_cutoff_exclusive=T,integration_end=R,bits=ctx.prec,
                odd_trace=encode(result),finite_part=encode(finite),hyperbolic_tail=encode(hyper_tail),
                archimedean_tail=encode(integral_tail),terms={k:encode(v) for k,v in terms.items()},
                discriminants=disk)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--bits',type=int,default=192)
    parser.add_argument('--cutoff',type=int,default=96)
    parser.add_argument('--denominator',type=int,choices=[4,16,20],default=4)
    parser.add_argument('--end',type=int,default=12)
    parser.add_argument('--indices',type=int,nargs='+',default=[1,2,3,5],choices=[1,2,3,5])
    args=parser.parse_args()
    ctx.prec=args.bits
    prefix='' if args.denominator==4 else f'window_1_{args.denominator}/'
    out=Path(f'results_selberg_geometry/{prefix}b{args.bits}_t{args.cutoff}_u{args.end}')
    out.mkdir(parents=True,exist_ok=True)
    for m in args.indices:
        result=trace(m,args.cutoff,args.end,args.denominator)
        (out/f'index_{m}.json').write_text(json.dumps(result,indent=2)+'\n')
        print(m,result['odd_trace']['display'],flush=True)
