"""Validated lower-height Hecke observables with fixed modular branches.

The rational branch maps are checked on whole real rectangles. Their analytic
continuations are integrated using Acb; no branch selection occurs inside the
complex integration callback. See inversion_proof.txt for the full argument.
"""
import argparse,contextlib,hashlib,io,json,math,time
from pathlib import Path
from certify_quasimode import arb,ctx,fmpq,polynomial,Moments,qpair,qtext
from certify_isolation import certify,dyadic,rounded_interval
from certify_hecke import rectangle
from flint import acb

BOXES={2:['1/8','6/25','9/8','5/4'],3:['9/50','6/25','6/5','32/25'],
       5:['41/200','6/25','6/5','61/50']}


def mul(m,n):
    a,b,c,d=m;e,f,g,h=n
    return (a*e+b*g,a*f+b*h,c*e+d*g,c*f+d*h)


def coords(m,x,y):
    a,b,c,d=m;den=(c*x+d)**2+c*c*y*y
    return ((a*x+b)*(c*x+d)+a*c*y*y)/den,(a*d-b*c)*y/den


def interval(a,b):return arb((a+b)/2,(b-a)/2)


def center_word(initial,box):
    a,b,c,d=map(qtext,box);x=(a+b)/2;y=(c+d)/2;m=initial;steps=[]
    for _ in range(20):
        xx,yy=coords(m,x,y);shift=math.floor(float(xx)+.5)
        m=mul((1,-shift,0,1),m);steps.append(['translate',shift])
        xx,yy=coords(m,x,y)
        if xx*xx+yy*yy>=1:
            return m,1 if xx>0 else -1,steps
        m=mul((0,-1,1,0),m);steps.append(['invert'])
    raise ValueError('Center reduction did not terminate.')


def prove_word(initial,box,m,sign,steps,Y,subdivisions=8):
    a,b,c,d=map(qtext,box);checks=0
    for i in range(subdivisions):
        xx=interval(a+(b-a)*i/subdivisions,a+(b-a)*(i+1)/subdivisions)
        for j in range(subdivisions):
            yy=interval(c+(d-c)*j/subdivisions,c+(d-c)*(j+1)/subdivisions)
            current=initial
            for k,step in enumerate(steps):
                if step[0]=='translate':
                    current=mul((1,-step[1],0,1),current)
                    tx,ty=coords(current,xx,yy)
                    if not (tx>arb('-0.5') and tx<arb('0.5')):
                        raise ArithmeticError(f'Translation not uniform: {initial}, cell {i},{j}.')
                    # If another inversion follows, prove the entire image
                    # lies inside the unit circle, not merely its center.
                    if k+1<len(steps):
                        if not tx*tx+ty*ty<1:
                            raise ArithmeticError(f'Inversion not uniform: {initial}, cell {i},{j}.')
                else:current=mul((0,-1,1,0),current)
            tx,ty=coords(current,xx,yy)
            if not (current==m and sign*tx>0 and sign*tx<arb('0.5') and tx*tx+ty*ty>1):
                raise ArithmeticError(f'Final modular region not uniform: {initial}, cell {i},{j}.')
            if not (ty>Y or ty<Y):raise ArithmeticError('Cutoff crosses the rectangle.')
            checks+=1
    # Check cutoff classification uniformly rather than allowing cell-dependent
    # choices. These initial boxes do not straddle the cutoff in any branch.
    tx,ty=coords(m,interval(a,b),interval(c,d))
    if ty>Y:zero=True
    elif ty<Y:zero=False
    else:raise ArithmeticError('Whole-box cutoff classification failed.')
    return dict(initial=list(initial),matrix=list(m),sign=sign,word=steps,
                certified_cells=checks,zero_above_cutoff=zero)


class Evaluator:
    def __init__(self,candidate):
        self.nx=candidate['nx'];self.ny=candidate['ny'];self.Y=qtext(candidate['Y'])
        self.bottom=qtext(candidate['y_basis_bottom'])
        self.cf=[qpair(v) for v in candidate['states'][0]['coefficient_rationals']]
    @staticmethod
    def leg(z,n):
        p=[z*0+1]
        if n>1:p.append(z)
        for k in range(1,n-1):p.append(((2*k+1)*z*p[k]-k*p[k-1])/(k+1))
        return p
    def __call__(self,x,y):
        px=self.leg(4*x-1,self.nx);py=self.leg((2*y-self.Y-self.bottom)/(self.Y-self.bottom),self.ny)
        value=x*0
        for i in range(self.nx):
            row=x*0
            for j in range(self.ny):row+=self.cf[i*self.ny+j]*py[j]
            value+=px[i]*row
        return x*(fmpq(1,2)-x)*(x*x+y*y-1)*(self.Y-y)**2*value


def integrate_branch(evaluate,branch,box,tolerance='1e-18',outer_first='x'):
    a,b,c,d=map(qtext,box);matrix=branch['matrix'];sign=branch['sign']
    if branch['zero_above_cutoff']:return acb(0),dict(evaluations=0,seconds=0)
    calls=0;start=time.monotonic();tol=arb(tolerance)
    if outer_first not in ('x','y'):raise ValueError('Integration order must be x or y.')
    if outer_first=='y':a,b,c,d=c,d,a,b
    def f(outer,inner):
        nonlocal calls
        calls+=1
        x,y=(outer,inner) if outer_first=='x' else (inner,outer)
        xx,yy=coords(matrix,x,y)
        return evaluate(x,y)*sign*evaluate(sign*xx,yy)/(y*y)
    def inner_bound(z):
        # The fixed branch is rational (meromorphic). Non-finite denominator
        # enclosures reject possible poles before asserting analyticity of its
        # integral as a function of the outer variable.
        total=acb(0)
        for k in range(4):
            left=c+(d-c)*k/4;right=c+(d-c)*(k+1)/4
            val=f(z,acb(interval(left,right)))
            if not val.is_finite():return acb('nan')
            total+=(right-left)*val
        return total
    def outer(x,analytic):
        if analytic:return inner_bound(x)
        return acb.integral(lambda y,analytic_y:f(x,y),acb(c),acb(d),
            rel_tol=tol,abs_tol=tol,eval_limit=2000,depth_limit=12)
    value=acb.integral(outer,acb(a),acb(b),rel_tol=tol,abs_tol=tol,
                       eval_limit=2000,depth_limit=12)
    return value,dict(evaluations=calls,seconds=time.monotonic()-start)


def main(prime,output,precision=256,tolerance='1e-18',order='x'):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    path=Path('results_certification/candidate_Y5_12x30.json')
    candidate=json.loads(path.read_text());box=BOXES[prime]
    with contextlib.redirect_stdout(io.StringIO()):iso=certify(path,768)
    ctx.prec=precision;evaluate=Evaluator(candidate);Y=arb(evaluate.Y)
    branches=[]
    for initial in [(prime,0,0,1)]+[(1,b,0,prime) for b in range(prime)]:
        m,sign,steps=center_word(initial,box)
        branch=prove_word(initial,box,m,sign,steps,Y)
        branches.append(branch)
    print('Certified branches',prime,[b['matrix'] for b in branches],flush=True)
    values=[]
    for k,branch in enumerate(branches):
        value,stats=integrate_branch(evaluate,branch,box,tolerance,order)
        print('Integral',prime,k,value.str(20),stats,flush=True)
        if not value.is_finite() or not value.imag.contains(0):raise ArithmeticError('Integral enclosure failed.')
        values.append(value.real)
        branch.update(integral_ball=value.real.str(35),
            integral_lower_exact=dyadic(value.real.lower()),
            integral_upper_exact=dyadic(value.real.upper()),stats=stats)
    ctx.prec=768
    u,_,_,Yq=polynomial(candidate);m=Moments(Yq,32,72)
    N=m.integrate(u*u);mass=rectangle(u*u,*map(qtext,box))
    if not (N>0 and mass>0):raise ArithmeticError('Positive whole and local norms were not established.')
    numerator=sum(values)/arb(prime).sqrt();quotient=numerator/mass
    angle2=arb(qpair(iso['angle_squared_upper_exact']))
    radius=2*(prime+1)/arb(prime).sqrt()*(angle2*N/mass).sqrt()
    if not (quotient.is_finite() and radius.is_finite() and radius>=0):
        raise ArithmeticError('Finite coefficient and nonnegative uncertainty bounds were not established.')
    result=dict(status='certified local Hecke coefficient enclosure with verified inversion branches',
        prime=prime,box=box,precision_bits=precision,integration_precision_bits=precision,
        norm_precision_bits=768,tolerance=tolerance,integration_order=order,
        branches=branches,candidate_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        isolation_verifier_sha256=hashlib.sha256(Path('certify_isolation.py').read_bytes()).hexdigest(),
        norm_verifier_sha256=hashlib.sha256(Path('certify_quasimode.py').read_bytes()).hexdigest(),
        rectangle_verifier_sha256=hashlib.sha256(Path('certify_hecke.py').read_bytes()).hexdigest(),
        verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        local_mass_ball=mass.str(40),captured_mass_fraction_ball=(mass/N).str(40),
        numerator_ball=numerator.str(40),quotient_ball=quotient.str(40),
        quotient_lower_exact=dyadic(quotient.lower()),quotient_upper_exact=dyadic(quotient.upper()),
        projection_squared_bound_exact=iso['angle_squared_upper_exact'],
        projection_error_radius_upper_exact=dyadic(radius.upper()),
        projection_error_radius_ball=radius.str(40),coefficient_interval=rounded_interval(quotient-radius,quotient+radius,12),
        coefficient_lower_exact=dyadic((quotient-radius).lower()),coefficient_upper_exact=dyadic((quotient+radius).upper()))
    (out/f'prime_{prime}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['prime','captured_mass_fraction_ball','quotient_ball','projection_error_radius_ball','coefficient_interval']},indent=2),flush=True)
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--prime',type=int,choices=[2,3,5],default=2)
    ap.add_argument('--output',default='results_inversion');ap.add_argument('--precision',type=int,default=256)
    ap.add_argument('--tolerance',default='1e-18');ap.add_argument('--order',choices=['x','y'],default='x');a=ap.parse_args()
    main(a.prime,a.output,a.precision,a.tolerance,a.order)
