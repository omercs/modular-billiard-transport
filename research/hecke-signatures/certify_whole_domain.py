"""Whole-domain prime-2 Hecke expectation for the isolated lowest odd state.

Nine analytically justified curved patches cover the three Hecke summands.
All square-root continuations use analytic=True. See whole_domain_proof.txt.
"""
import argparse,contextlib,hashlib,io,json,time
from pathlib import Path
from certify_quasimode import arb,ctx,fmpq,polynomial,Moments,qpair,qtext
from certify_isolation import certify,dyadic,rounded_interval
from certify_inversion import Evaluator,coords,mul,interval
from flint import acb,fmpq_mpoly_ctx,fmpq_poly


PATCHES=[
 dict(name='up_left',term='2z',x=['0','1/4'],low='g',high='Y2',matrix=[2,0,0,1],sign=1),
 dict(name='up_right',term='2z',x=['1/4','1/2'],low='g',high='Y2',matrix=[2,-1,0,1],sign=-1),
 dict(name='down0_invert_left',term='z/2',x=['0','1/4'],low='g',high='b',matrix=[0,-2,1,0],sign=-1),
 dict(name='down0_invert_translate',term='z/2',x=['1/4','1/2'],low='g',high='a',matrix=[1,-2,1,0],sign=1),
 dict(name='down0_invert_right',term='z/2',x=['1/4','1/2'],low='a',high='b',matrix=[0,-2,1,0],sign=-1),
 dict(name='down0_direct',term='z/2',x=['0','1/2'],low='b',high='Y',matrix=[1,0,0,2],sign=1),
 dict(name='down1_invert_translate',term='(z+1)/2',x=['0','1/2'],low='g',high='c',matrix=[-1,-1,1,-1],sign=-1),
 dict(name='down1_invert',term='(z+1)/2',x=['0','1/2'],low='c',high='d',matrix=[0,-2,1,-1],sign=1),
 dict(name='down1_direct',term='(z+1)/2',x=['0','1/2'],low='d',high='Y',matrix=[1,-1,0,2],sign=-1),
]


def radicand(name,x):
    if name=='g':return 1-x*x
    if name=='a':return 4*x-x*x
    if name=='b':return 4-x*x
    if name=='c':return 3-2*x-x*x
    if name=='d':return 3+2*x-x*x
    raise ValueError(name)


def height(name,x):
    if name=='Y':return x*0+5
    if name=='Y2':return x*0+fmpq(5,2)
    # Required even when the real integration path misses the branch cut:
    # complex enclosures used for quadrature error estimates may cross it.
    return radicand(name,x).sqrt(analytic=True)


def squared_height(name):
    return fmpq_poly({'g':[1,0,-1],'a':[0,4,-1],'b':[4,0,-1],
       'c':[3,-2,-1],'d':[3,2,-1],'Y':[25],'Y2':[fmpq(25,4)]}[name])


def quadratic_minimum(p,left,right):
    if p.degree()>2:raise ValueError('Only exact quadratic sign checks are implemented.')
    values=[p(left),p(right)]
    if p[2]!=0:
        vertex=-p[1]/(2*p[2])
        if left<vertex<right:values.append(p(vertex))
    return min(values)


def verify_partition(patches):
    """Prove coverage and each branch domain by exact rational inequalities."""
    xp=fmpq_poly([0,1]);terms={'2z','z/2','(z+1)/2'}
    if {p['term'] for p in patches}!=terms:raise ValueError('Missing or unknown Hecke summand.')
    certificates=[]
    for patch in patches:
        left,right=map(qtext,patch['x'])
        if not 0<=left<right<=fmpq(1,2):raise ValueError('Invalid x interval.')
        low=squared_height(patch['low']);high=squared_height(patch['high'])
        if high==low:raise ValueError('Zero-area patches are not accepted.')
        qlo=low+xp*xp;qhi=high+xp*xp;M=tuple(patch['matrix']);sign=patch['sign']
        inequalities={'positive_lower_radicand':low,'nonnegative_height':high-low,
                      'above_physical_arc':qlo-1,'below_source_cutoff':25-high}
        if patch['term']=='2z':
            inequalities['below_upward_cutoff']=fmpq(25,4)-high
            if M==(2,0,0,1) and sign==1:inequalities['left_half']=fmpq(1,4)-xp
            elif M==(2,-1,0,1) and sign==-1:inequalities['right_half']=xp-fmpq(1,4)
            else:raise ValueError('Invalid upward branch/sign.')
        elif patch['term']=='z/2':
            if M==(1,0,0,2) and sign==1:inequalities['outside_circle']=qlo-4
            elif M==(0,-2,1,0) and sign==-1:
                inequalities.update(untranslated_strip=qlo-4*xp,inside_circle=4-qhi)
            elif M==(1,-2,1,0) and sign==1:
                inequalities['translated_strip']=4*xp-qhi
            else:raise ValueError('Invalid first downward branch/sign.')
        else:
            if M==(1,-1,0,2) and sign==-1:inequalities['outside_circle']=qlo-3-2*xp
            elif M==(0,-2,1,-1) and sign==1:
                inequalities.update(untranslated_strip=qlo-3+2*xp,inside_circle=3+2*xp-qhi)
            elif M==(-1,-1,1,-1) and sign==-1:
                inequalities['translated_strip']=3-2*xp-qhi
            else:raise ValueError('Invalid second downward branch/sign.')
        minima={name:quadratic_minimum(p,left,right) for name,p in inequalities.items()}
        if minima['positive_lower_radicand']<=0 or any(v<0 for v in minima.values()):
            raise ValueError(f'Branch inequality failed: {patch["name"]}: {minima}')
        certificates.append(dict(name=patch['name'],x=patch['x'],minimum_bounds={k:str(v) for k,v in minima.items()}))
    chains=[]
    for term in sorted(terms):
        subset=[p for p in patches if p['term']==term]
        breaks=sorted({fmpq(0),fmpq(1,2)}|{qtext(e) for p in subset for e in p['x']})
        for left,right in zip(breaks[:-1],breaks[1:]):
            middle=(left+right)/2
            active=[p for p in subset if qtext(p['x'][0])<middle<qtext(p['x'][1])]
            active.sort(key=lambda p:squared_height(p['low'])(middle))
            expected=squared_height('g')
            for p in active:
                if squared_height(p['low'])!=expected:
                    raise ValueError(f'Gap, overlap or duplicate in {term} over ({left},{right}).')
                expected=squared_height(p['high'])
            top=squared_height('Y2' if term=='2z' else 'Y')
            if expected!=top:raise ValueError(f'Incomplete coverage of {term} over ({left},{right}).')
            chains.append(dict(term=term,x=[str(left),str(right)],patches=[p['name'] for p in active]))
    return dict(branch_inequalities=certificates,vertical_coverage_chains=chains,
        scope='Exact almost-everywhere coverage; all boundary curves are explicitly described in the proof.')


def coverage_identities(patches=None):
    """Exact algebraic identities; sign implications are in the proof file."""
    patches=PATCHES if patches is None else patches
    partition=verify_partition(patches)
    pc=fmpq_mpoly_ctx.get(('x','y'),'lex');x,y=pc.gens();q=x*x+y*y;r=(1-x)**2+y*y
    expected={
      (2,0,0,1):4*q-1,(2,-1,0,1):4*(q-x),
      (0,-2,1,0):q*(4-q),(1,-2,1,0):4*q*(1-x),
      (1,0,0,2):4*(q-4),(-1,-1,1,-1):4*x*r,
      (0,-2,1,-1):r*(4-r),(1,-1,0,2):4*(r-4)}
    circles={}
    for matrix,target in expected.items():
        a,b,c,d=matrix;D=(c*x+d)**2+c*c*y*y
        X=(a*x+b)*(c*x+d)+a*c*y*y;Y=(a*d-b*c)*y
        assert a*d-b*c==2 and X*X+Y*Y-D*D==target
        circles[str(matrix)]=str(target)
    differences={
        'a^2-g^2':radicand('a',x)-radicand('g',x),
        'b^2-a^2':radicand('b',x)-radicand('a',x),
        'b^2-g^2':radicand('b',x)-radicand('g',x),
        'c^2-g^2':radicand('c',x)-radicand('g',x),
        'd^2-c^2':radicand('d',x)-radicand('c',x)}
    assert differences['a^2-g^2']==4*x-1
    assert differences['b^2-a^2']==4-4*x
    assert differences['b^2-g^2']==3
    assert differences['c^2-g^2']==2-2*x
    assert differences['d^2-c^2']==4*x
    # Cumulative S/T words, independent of the coordinate expansions above.
    S=(0,-1,1,0);Tm=(1,-1,0,1);Tp=(1,1,0,1)
    assert mul(Tp,mul(S,(1,0,0,2)))==(1,-2,1,0)
    assert mul(Tm,mul(S,mul(Tm,(1,1,0,2))))==(-1,-1,1,-1)
    assert mul(S,mul(Tm,(1,1,0,2)))==(0,-2,1,-1)
    return dict(status='exact coverage, branch inequalities and identities passed',patch_count=len(patches),
       partition=partition,
       circle_numerators=circles,radicand_differences={k:str(v) for k,v in differences.items()},
       source_cutoff='y>5 gives zero',upward_cutoff='y>5/2 gives zero',
       downward_height_bound_squared='16/3 < 25',
       analytic_counting_argument='whole_domain_proof.txt; identities do not replace its inequalities')


def integrand(evaluate,patch,x,t):
    low=height(patch['low'],x);high=height(patch['high'],x);jac=high-low
    y=low+t*jac;xx,yy=coords(patch['matrix'],x,y);sgn=patch['sign']
    return evaluate(x,y)*sgn*evaluate(sgn*xx,yy)*jac/(y*y)


def integrate_patch(evaluate,patch,precision=256,tolerance='1e-18',order='x',xsplit=2):
    ctx.prec=precision;start=time.monotonic();calls=0;values=[]
    left,right=map(qtext,patch['x']);tol=arb(tolerance)
    if order not in ('x','t'):raise ValueError('Order must be x or t.')
    def f(outer,inner):
        nonlocal calls
        calls+=1
        x,t=(outer,inner) if order=='x' else (inner,outer)
        return integrand(evaluate,patch,x,t)
    for tile in range(xsplit):
        a=left+(right-left)*tile/xsplit;b=left+(right-left)*(tile+1)/xsplit
        c=fmpq(0);d=fmpq(1)
        if order=='t':a,b,c,d=c,d,a,b
        def outer(z,analytic):
            if analytic:
                total=acb(0)
                for k in range(8):
                    l=c+(d-c)*k/8;r=c+(d-c)*(k+1)/8
                    value=f(z,acb(interval(l,r)))
                    if not value.is_finite():return acb('nan')
                    total+=(r-l)*value
                return total
            return acb.integral(lambda w,analytic_inner:f(z,w),acb(c),acb(d),
                 rel_tol=tol,abs_tol=tol,eval_limit=4000,depth_limit=16)
        value=acb.integral(outer,acb(a),acb(b),rel_tol=tol,abs_tol=tol,
                          eval_limit=4000,depth_limit=16)
        if not value.is_finite() or not value.imag.contains(0):
            raise ArithmeticError(f'No finite real enclosure for {patch["name"]}, tile {tile}.')
        values.append(value.real)
    value=sum(values)
    return value,dict(name=patch['name'],integral_ball=value.str(45),
        integral_lower_exact=dyadic(value.lower()),integral_upper_exact=dyadic(value.upper()),
        evaluations=calls,seconds=time.monotonic()-start,precision_bits=precision,
        tolerance=tolerance,order=order,xsplit=xsplit)


def main(output='results_whole_domain',precision=256,tolerance='1e-18',order='x',xsplit=2):
    if not isinstance(xsplit,int) or xsplit<1:raise ValueError('xsplit must be a positive integer.')
    start=time.monotonic();out=Path(output);out.mkdir(parents=True,exist_ok=True)
    coverage=coverage_identities();(out/'coverage.json').write_text(json.dumps(coverage,indent=2)+'\n')
    path=Path('results_certification/candidate_Y5_12x30.json');source=path.read_bytes()
    candidate=json.loads(source);evaluate=Evaluator(candidate)
    if evaluate.Y!=5:raise ValueError('This complete partition is proved for Y=5.')
    with contextlib.redirect_stdout(io.StringIO()):isolation=certify(path,768)
    values=[];records=[]
    for patch in PATCHES:
        value,record=integrate_patch(evaluate,patch,precision,tolerance,order,xsplit)
        values.append(value);records.append(record)
        print(patch['name'],value.str(22),record['evaluations'],round(record['seconds'],3),flush=True)
        (out/'patch_integrals.json').write_text(json.dumps(records,indent=2)+'\n')
    ctx.prec=768;u,_,_,Y=polynomial(candidate);N=Moments(Y,32,72).integrate(u*u)
    numerator=sum(values)/arb(2).sqrt();Q=numerator/N
    s2=arb(qpair(isolation['angle_squared_upper_exact']))
    error=2*(3/arb(2).sqrt())*s2
    if not (N>0 and Q.is_finite() and error>=0):raise ArithmeticError('Invalid expectation bound.')
    result=dict(status='certified whole-domain prime-2 Hecke expectation and coefficient enclosure',
        prime=2,candidate=str(path),candidate_sha256=hashlib.sha256(source).hexdigest(),
        verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        helper_hashes={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in
            ['certify_inversion.py','certify_isolation.py','certify_hecke.py','certify_quasimode.py']},
        patches=PATCHES,coverage=coverage,patch_integrals=records,
        integration_precision_bits=precision,norm_precision_bits=768,tolerance=tolerance,
        order=order,xsplit=xsplit,full_norm_ball=N.str(50),numerator_ball=numerator.str(50),
        expectation_ball=Q.str(50),expectation_lower_exact=dyadic(Q.lower()),
        expectation_upper_exact=dyadic(Q.upper()),spectral_error_ball=error.str(45),
        spectral_error_upper_exact=dyadic(error.upper()),projection_squared_bound_exact=isolation['angle_squared_upper_exact'],
        coefficient_interval=rounded_interval(Q-error,Q+error,15),
        coefficient_lower_exact=dyadic((Q-error).lower()),coefficient_upper_exact=dyadic((Q+error).upper()),
        scope='One prime for the isolated first odd state; other state/prime status unchanged.',
        seconds=time.monotonic()-start)
    (out/'certificate.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['expectation_ball','spectral_error_ball','coefficient_interval','seconds']},indent=2))
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='results_whole_domain')
    ap.add_argument('--precision',type=int,default=256);ap.add_argument('--tolerance',default='1e-18')
    ap.add_argument('--order',choices=['x','t'],default='x');ap.add_argument('--xsplit',type=int,default=2)
    a=ap.parse_args();main(a.output,a.precision,a.tolerance,a.order,a.xsplit)
