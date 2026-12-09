"""Whole-domain prime-5 integrations after a passing height-eight screen."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path

from certify_quasimode import ctx,fmpq,fmpq_mpoly_ctx,polynomial,qtext,arb
from certify_odd_prime import save,digest,height
from certify_isolation import dyadic
from certify_inversion import coords,interval
from flint import acb,acb_poly
from check_odd_prime import read
from eighth_full_prime import power_rows
from eighth_height8_trial import FIT,OUT
from check_eighth_height8 import SCREEN
from eighth_height8_cover import audit

DEST=OUT/'prime5'
CONFIG=DEST/'configuration.json'


def configuration():
    screen=read(SCREEN)
    assert screen['passed'] and F(screen['squared_leakage_upper'])<=F('1.02e-14') and screen['trial_hash']==digest(FIT)
    geom=audit()
    wave,_,_,cap=polynomial(read(FIT),7)
    x,y=fmpq_mpoly_ctx.get(('x','y'),'lex').gens()
    poly=0*x
    for row in reversed(power_rows(read(FIT))):
        v=0*y
        for c in reversed(row.coeffs()):
            v=v*((8*y-35)/29)+c
        poly=poly*(4*x-1)+v
    assert cap==8 and wave==x*(fmpq(1,2)-x)*(x*x+y*y-1)*(8-y)**2*poly
    for p in geom['patches']:
        if p['term']=='up':
            a,b,c,d=p['matrix']
            assert (a,c,d)==(5,0,1) and {p['sign']*(5*F(x)+b) for x in p['x']}=={0,F(1,2)}
    ctx.prec=256
    areas={}
    for p in geom['patches']:
        l,r=map(qtext,p['x'])
        low,high=[tuple(map(qtext,p[k])) for k in ('low','high')]
        a=acb.integral(lambda z,analytic:1/height(low,z)-1/height(high,z),acb(l),acb(r),
                       abs_tol=arb('1e-31'),rel_tol=arb('1e-31'))
        assert a.is_finite() and a.imag.contains(0) and a.real>0
        areas[p['term']]=areas.get(p['term'],arb(0))+a.real
    totals={}
    for term,a in areas.items():
        expected=arb.pi()/6-arb(5 if term=='up' else 1)/16
        assert a.overlaps(expected) and a.rad()<arb('1e-26')
        totals[str(term)]=[dyadic(a.lower()),dyadic(a.upper())]
    return dict(state=8,prime=5,height=8,geometry=geom,area=totals,screen_hash=digest(SCREEN),trial_hash=digest(FIT),
                source_hash=digest(__file__),cover_hash=digest('eighth_height8_cover.py'))


@lru_cache(maxsize=2)
def coeffs(bits,tag):
    assert tag==digest(FIT)
    return [acb_poly([acb(c) for c in row.coeffs()]) for row in power_rows(read(FIT))]


def split_shape(name,order):
    # Split both dimensions on the cells that dominated the preceding audit.
    if name in ('p5_06','p5_10'):
        return (8,4) if order=='x' else (8,3)
    if name in ('p5_08','p5_22','p5_38','p5_39','p5_36'):
        return (4,2) if order=='x' else (4,3)
    return (1,2) if order=='x' else (2,1)


def jobpath(order,name,i,j):
    return DEST/order/f'{name}_{i:02d}_{j:02d}.json'


def integrate(p,order,i,j,config_hash,trial_hash):
    bits=288 if order=='x' else 384
    ctx.prec=bits
    rows=coeffs(bits,trial_hash)
    def wave(x,y):
        z=(8*y-35)/29
        return x*(fmpq(1,2)-x)*(x*x+y*y-1)*(8-y)**2*acb_poly([r(z) for r in rows])(4*x-1)
    nx,nt=split_shape(p['name'],order)
    l,r=map(qtext,p['x'])
    x0,x1=l+(r-l)*i/nx,l+(r-l)*(i+1)/nx
    t0,t1=fmpq(j,nt),fmpq(j+1,nt)
    low,high=[tuple(map(qtext,p[k])) for k in ('low','high')]
    options=dict(abs_tol=arb('1e-18'),rel_tol=arb('1e-18'),eval_limit=12000,depth_limit=28)
    a,b,c,d=(x0,x1,t0,t1) if order=='x' else (t0,t1,x0,x1)
    def integrand(z,w):
        x,t=(z,w) if order=='x' else (w,z)
        L=height(low,x)
        jac=height(high,x)-L
        y=L+t*jac
        X,Y=coords(p['matrix'],x,y)
        return wave(x,y)*p['sign']*wave(p['sign']*X,Y)*jac/(y*y)
    def outer(z,analytic):
        if not analytic:
            return acb.integral(lambda w,flag:integrand(z,w),acb(c),acb(d),**options)
        total=acb(0)
        for h in range(8):
            u,v=c+(d-c)*h/8,c+(d-c)*(h+1)/8
            value=integrand(z,acb(interval(u,v)))
            if not value.is_finite():return acb('nan')
            total+=(v-u)*value
        return total
    v=acb.integral(outer,acb(a),acb(b),**options)
    assert v.is_finite() and v.imag.contains(0)
    return dict(name=p['name'],order=order,bits=bits,i=i,j=j,x=list(map(str,(x0,x1))),t=list(map(str,(t0,t1))),
                config_hash=config_hash,trial_hash=trial_hash,lower=dyadic(v.real.lower()),upper=dyadic(v.real.upper()))


def run(workers):
    cfg=configuration()
    DEST.mkdir(exist_ok=True)
    if CONFIG.exists():assert cfg==read(CONFIG)
    save(CONFIG,cfg)
    tag=digest(CONFIG)
    jobs=[]
    for p in cfg['geometry']['patches']:
        for order in ('x','t'):
            (DEST/order).mkdir(exist_ok=True)
            nx,nt=split_shape(p['name'],order)
            for i in range(nx):
                for j in range(nt):
                    path=jobpath(order,p['name'],i,j)
                    if not path.exists():jobs.append((p,order,i,j,path))
    # Start high-cost cells first, so their completion does not delay easier cells.
    jobs.sort(key=lambda j:-int(j[0]['name'] in ('p5_06','p5_10','p5_38')))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(integrate,p,o,i,j,tag,cfg['trial_hash']):path for p,o,i,j,path in jobs}
        for count,f in enumerate(as_completed(futures),1):
            save(futures[f],f.result())
            if count%40==0 or count==len(jobs):print(count,'of',len(jobs),'tiles',flush=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions.')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers',type=int,default=12)
    run(ap.parse_args().workers)
