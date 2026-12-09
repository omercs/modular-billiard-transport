"""Whole-domain T2 expectation for the frozen seventh odd state (cutoff Y=7)."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction as F
from pathlib import Path

from certify_quasimode import arb,ctx,fmpq,legendre,qpair,qtext,polynomial,Moments
from certify_isolation import dyadic
from certify_inversion import coords,interval,Evaluator
from certify_whole_domain import PATCHES
from certify_odd_prime import digest,save,height
from check_odd_prime import read,audit_interfaces
from odd_prime_cover import canonical,minimum,difference,curve,at
from flint import acb,acb_poly,fmpq_poly

OUT=Path('results_seventh_full')
SRC=Path('results_selberg_geometry')
CANDIDATE=SRC/'candidate_seven_Y7_18x48.json'
PIN='c790e1e982fc7be5d619e87a9fb9f95a65ea1d57611e9bdea5cb3a24e87c803b'
EDGES={'g':curve(k=1),'a':curve(m=4),'b':curve(k=4),'c':curve(m=-2,k=3),
       'd':curve(m=2,k=3),'Y':curve(1,0,49),'Y2':curve(1,0,F(49,4))}
TERMS={'2z':'up','z/2':0,'(z+1)/2':1}


def geometry():
    patches=[dict(name=t['name'],term=TERMS[t['term']],x=t['x'],matrix=t['matrix'],sign=t['sign'],
                  low=list(map(str,EDGES[t['low']])),high=list(map(str,EDGES[t['high']]))) for t in PATCHES]
    check_cover(patches)
    return patches


def check_cover(patches):
    for term in ('up',0,1):
        active=[p for p in patches if p['term']==term]
        top=EDGES['Y2' if term=='up' else 'Y']
        for p in active:
            a,b,c,d=p['matrix']
            if a*d-b*c!=2 or p['sign'] not in (1,-1):
                raise ValueError('Invalid matrix or sign')
            if term=='up':
                if a%2 or c!=0 or abs(d)!=1:
                    raise ValueError('Wrong upward image')
            elif (b-a*term)%2 or (d-c*term)%2:
                raise ValueError('Wrong downward image')
            l,r=map(F,p['x'])
            low,high=[tuple(map(F,p[k])) for k in ('low','high')]
            constraints=[difference(high,low),difference(low,EDGES['g']),difference(top,high)]
            for v,w,k in canonical(p['matrix'],p['sign']):
                for h,m,b0 in [low,high]:
                    constraints.append((v*h,v*m+w,v*b0+k))
            if not 0<=l<r<=F(1,2) or low==high or any(minimum(f,l,r)<0 for f in constraints):
                raise ValueError('Invalid source area, canonical branch, or cutoff')
        cuts=sorted({F(0),F(1,2)}|{F(x) for p in active for x in p['x']})
        for l,r in zip(cuts,cuts[1:]):
            x=(l+r)/2
            cells=sorted((p for p in active if F(p['x'][0])<x<F(p['x'][1])),
                         key=lambda p:at(tuple(map(F,p['low'])),x))
            last=EDGES['g']
            for p in cells:
                if tuple(map(F,p['low']))!=last:
                    raise ValueError('Vertical gap or duplicate')
                last=tuple(map(F,p['high']))
            if last!=top:
                raise ValueError('Missing cutoff or cell')
    if set(p['term'] for p in patches)!={'up',0,1}:
        raise ValueError('Invalid summands')


class Trial:
    """Evaluate the rational Legendre polynomial using compiled ball polynomials."""
    def __init__(self,data):
        n,m=data['nx'],data['ny']
        self.Y=qtext(data['Y'])
        self.bottom=qtext(data['y_basis_bottom'])
        assert self.Y==7
        z=fmpq_poly([0,1])
        lx,ly=legendre(z,n),legendre(z,m)
        cf=list(map(qpair,data['states'][6]['coefficient_rationals']))
        assert len(cf)==n*m
        yrows=[sum((cf[i*m+j]*ly[j] for j in range(m)),fmpq_poly()) for i in range(n)]
        self.rows=[]
        for k in range(n):
            row=sum((lx[i][k]*yrows[i] for i in range(k,n)),fmpq_poly())
            self.rows.append(acb_poly([acb(v) for v in row.coeffs()]))
    def __call__(self,x,y):
        X=4*x-1
        Y=(2*y-self.Y-self.bottom)/(self.Y-self.bottom)
        val=acb_poly([row(Y) for row in self.rows])(X)
        return x*(fmpq(1,2)-x)*(x*x+y*y-1)*(self.Y-y)**2*val


def patch_integral(index,patch,order):
    bits,tiles=(256,1) if order=='x' else (384,2)
    ctx.prec=bits
    data=read(CANDIDATE)
    trial=Trial(data)
    original=Evaluator({**data,'states':[data['states'][6]]})
    for x,y in [(acb(1)/8,acb(3)/2),(acb(3)/8,acb(13)/2)]:
        assert trial(x,y).overlaps(original(x,y))
    low,high=(tuple(map(qtext,patch[k])) for k in ('low','high'))
    left,right=map(qtext,patch['x'])
    sign=patch['sign']
    calls=0
    def value(a,b):
        nonlocal calls
        calls+=1
        x,t=(a,b) if order=='x' else (b,a)
        L=height(low,x)
        J=height(high,x)-L
        y=L+t*J
        X,Y=coords(patch['matrix'],x,y)
        return trial(x,y)*sign*trial(sign*X,Y)*J/y**2
    tol=arb('1e-16')
    options=dict(abs_tol=tol,rel_tol=tol,eval_limit=6000,depth_limit=20)
    total=arb(0)
    for i in range(tiles):
        a,b=left+(right-left)*i/tiles,left+(right-left)*(i+1)/tiles
        c,d=fmpq(0),fmpq(1)
        if order=='t':
            a,b,c,d=c,d,a,b
        def outer(z,analytic):
            if analytic:
                uniform=acb(0)
                for k in range(8):
                    l,r=c+(d-c)*k/8,c+(d-c)*(k+1)/8
                    v=value(z,acb(interval(l,r)))
                    if not v.is_finite():
                        return acb('nan')
                    uniform+=(r-l)*v
                return uniform
            return acb.integral(lambda w,flag:value(z,w),acb(c),acb(d),**options)
        part=acb.integral(outer,acb(a),acb(b),**options)
        if not part.is_finite() or not part.imag.contains(0):
            raise ArithmeticError(patch['name'])
        total+=part.real
    return dict(index=index,patch=patch,bits=bits,x_tiles=tiles,order=order,calls=calls,
                lower=dyadic(total.lower()),upper=dyadic(total.upper()),display=total.str(26))


def run(order,workers):
    assert digest(CANDIDATE)==PIN
    patches=geometry()
    out=OUT/order
    out.mkdir(parents=True,exist_ok=True)
    config=dict(state=7,index=6,prime=2,cutoff=7,order=order,candidate=PIN,
                sources={s:digest(s) for s in [__file__,'certify_whole_domain.py','certify_odd_prime.py',
                  'odd_prime_cover.py','certify_inversion.py','certify_quasimode.py','check_odd_prime.py']},
                patches=patches,interface_segments=audit_interfaces(patches))
    # Use a stable name in the serialized configuration across project copies.
    config['sources']['seventh_full_prime.py']=config['sources'].pop(__file__)
    config_path=out/'config.json'
    if config_path.exists() and read(config_path)!=config:
        raise ValueError('Incompatible saved configuration')
    save(config_path,config)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs=[pool.submit(patch_integral,i,t,order) for i,t in enumerate(patches)
              if not (out/f'patch_{i}.json').exists()]
        for job in as_completed(jobs):
            result=job.result()
            save(out/f"patch_{result['index']}.json",result)
            print(order,result['index'],result['display'],flush=True)
    ctx.prec=1024
    mode='recurrence' if order=='x' else 'hypergeometric'
    data=read(CANDIDATE)
    u,res,mu,Y=polynomial(data,6)
    products=[u*u,u*res,res*res]
    degrees=list(zip(*(p.degrees() for p in products)))
    moments=Moments(Y,*(max(map(int,d)) for d in degrees),mode)
    N,C,E=[moments.integrate(p) for p in products]
    rho=arb(mu)+C/N
    variance=E/N-(C/N)**2
    pred=read(SRC/'seventh_prediction.json')
    gap=min((rho-arb(qtext(pred['known_levels'][5][1]))).lower(),
            (arb(qtext(pred['eighth_strict_lower']))-rho).lower())
    angle=variance/gap**2
    assert N>0 and variance>0 and gap>0 and 0<angle<1
    sums=[arb(0),arb(0)]
    hashes=[]
    for i,patch in enumerate(patches):
        path=out/f'patch_{i}.json'
        row=read(path)
        assert row['order']==order and row['patch']==patch and row['index']==i
        for j,k in enumerate(('lower','upper')):
            sums[j]+=arb(qpair(row[k]))
        hashes.append(digest(path))
    ql,qh=[s/(arb(2).sqrt()*N) for s in sums]
    assert ql>-3/arb(2).sqrt() and qh<3/arb(2).sqrt()
    save(out/'expectation.json',dict(expectation=[dyadic(ql.lower()),dyadic(qh.upper())],
         norm=N.str(45),variance=variance.str(45),rho=rho.str(40),gap_lower=dyadic(gap),
         projection_upper=dyadic(angle.upper()),spectral_source=digest(SRC/'seventh_prediction.json'),
         moment_method=mode,config=digest(config_path),patch_hashes=hashes))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('order',choices=['x','t'])
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    run(args.order,args.workers)
