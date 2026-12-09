"""Integrate the certified covers and enclose the true Hecke coefficients."""
import argparse
import contextlib
import hashlib
import io
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from certify_quasimode import Moments, arb, ctx, polynomial, qpair, qtext
from certify_isolation import certify, dyadic, rounded_interval
from certify_inversion import Evaluator, coords, interval
from odd_prime_cover import build, check
from flint import acb

CANDIDATE=Path('results_certification/candidate_Y5_12x30.json')
SOURCES=['odd_prime_cover.py','certify_odd_prime.py','certify_quasimode.py',
         'certify_isolation.py','certify_inversion.py','certify_hecke.py']
CANDIDATE_HASH='bd374c0fc0c29ea0338684148259fef405fc2792139279c084485983dbd5e989'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,data):
    temporary=path.with_suffix(f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(data,indent=2)+'\n')
    temporary.replace(path)


def height(edge,x):
    h,m,k=edge
    return (((h-1)*x+m)*x+k).sqrt(analytic=True)


def integrate(job):
    idx,patch,settings=job
    ctx.prec=settings['bits']
    trial=Evaluator(json.loads(CANDIDATE.read_text()))
    assert trial.Y==5
    low,high=(tuple(map(qtext,patch[key])) for key in ('low','high'))
    left,right=map(qtext,patch['x'])
    sign=patch['sign']
    reverse=settings['order']=='t'
    nsplit=settings['subdivisions']
    tol=arb(settings['tolerance'])
    options=dict(rel_tol=tol,abs_tol=tol,eval_limit=6000,depth_limit=20)
    start=time.monotonic()
    calls=0
    def value(z,w):
        nonlocal calls
        calls+=1
        x,t=(w,z) if reverse else (z,w)
        lower=height(low,x)
        jac=height(high,x)-lower
        y=lower+t*jac
        xx,yy=coords(patch['matrix'],x,y)
        return trial(x,y)*sign*trial(sign*xx,yy)*jac/(y*y)
    total=arb(0)
    for tile in range(nsplit):
        a=left+(right-left)*tile/nsplit
        b=left+(right-left)*(tile+1)/nsplit
        c,d=qtext(0),qtext(1)
        if reverse:
            a,b,c,d=c,d,a,b
        def outer(z,analytic):
            if analytic:
                bound=acb(0)
                for i in range(8):
                    l=c+(d-c)*i/8
                    r=c+(d-c)*(i+1)/8
                    box=value(z,acb(interval(l,r)))
                    if not box.is_finite():
                        return acb('nan')
                    bound+=(r-l)*box
                return bound
            return acb.integral(lambda w,analytic_inner:value(z,w),acb(c),acb(d),**options)
        piece=acb.integral(outer,acb(a),acb(b),**options)
        if not piece.is_finite() or not piece.imag.contains(0):
            raise ArithmeticError(f'Integration failed on patch {idx} tile {tile}')
        total+=piece.real
    return dict(index=idx,patch=patch,lower=dyadic(total.lower()),upper=dyadic(total.upper()),
                evaluations=calls,seconds=time.monotonic()-start,display=total.str(24))


def run(p,order,workers):
    patches=build(p)
    settings=dict(prime=p,order=order,bits=256 if order=='x' else 384,
                  subdivisions=1 if order=='x' else 2,tolerance='1e-16')
    output=Path(f'results_odd_prime/p{p}/{order}')
    output.mkdir(parents=True,exist_ok=True)
    if digest(CANDIDATE)!=CANDIDATE_HASH:
        raise ValueError('Frozen candidate hash changed')
    config=dict(settings=settings,candidate_hash=digest(CANDIDATE),
                sources={s:digest(s) for s in SOURCES},patches=patches)
    frozen=output/'config.json'
    if frozen.exists() and json.loads(frozen.read_text())!=config:
        raise ValueError('Cannot reuse checkpoints from different inputs')
    save(frozen,config)
    save(output.parent/'coverage.json',dict(prime=p,patches=patches,coverage=check(p,patches)))
    files=[output/f'patch_{i:02}.json' for i in range(len(patches))]
    jobs=[(i,patch,settings) for i,patch in enumerate(patches) if not files[i].exists()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(integrate,job) for job in jobs]):
            record=f.result()
            save(files[record['index']],record)
            print(p,order,record['index'],record['display'],flush=True)
    ctx.prec=768
    lower=arb(0)
    upper=arb(0)
    for i,path in enumerate(files):
        record=json.loads(path.read_text())
        assert record['index']==i and record['patch']==patches[i]
        lower+=arb(qpair(record['lower']))
        upper+=arb(qpair(record['upper']))
    u,_,_,Y=polynomial(json.loads(CANDIDATE.read_text()))
    N=Moments(Y,32,72).integrate(u*u)
    assert N>0
    with contextlib.redirect_stdout(io.StringIO()):
        iso=certify(CANDIDATE,768)
    t=arb(qpair(iso['angle_squared_upper_exact']))
    M=(p+1)/arb(p).sqrt()
    ql=lower/(N*arb(p).sqrt())
    qh=upper/(N*arb(p).sqrt())
    assert ql>=-M and qh<=M and 0<=t<1
    lo=(ql-M*t)/(1-t)
    hi=(qh+M*t)/(1-t)
    result=dict(settings=settings,trial_norm=N.str(40),projection_squared=iso['angle_squared_upper_exact'],
                expectation=[dyadic(ql.lower()),dyadic(qh.upper())],
                coefficient=[dyadic(lo.lower()),dyadic(hi.upper())],
                decimal=rounded_interval(lo,hi,13),config_hash=digest(frozen),
                patch_hashes=[digest(path) for path in files])
    save(output/'certificate.json',result)
    print(p,order,'finished',result['decimal'],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('prime',type=int,choices=[3,5])
    ap.add_argument('order',choices=['x','t'])
    ap.add_argument('--workers',type=int,default=3)
    args=ap.parse_args()
    run(args.prime,args.order,args.workers)
