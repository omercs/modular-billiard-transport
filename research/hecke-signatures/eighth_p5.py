"""Whole-domain prime-5 expectation on the frozen eighth odd state."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from certify_quasimode import Moments, arb, ctx, polynomial, qpair, qtext
from certify_isolation import dyadic
from certify_odd_prime import digest, save
from check_odd_prime import read
from eighth_full_prime import CANDIDATE, INPUT, PIN, SOURCES, STATE_INDEX, integrate_patch
from eighth_p5_cover import audit

OUT=Path('results_eighth_p5')
COVER=OUT/'coverage.json'
PROTOCOL=Path('eighth_p5_protocol.txt')
PRED=INPUT/'prediction.json'
WITNESS=INPUT/'witness.json'


def prepare():
    assert digest(CANDIDATE)==PIN and STATE_INDEX==7
    cap=read(CANDIDATE)['Y']
    assert qtext(cap)==7 and len(read(CANDIDATE)['states'])==8
    OUT.mkdir(exist_ok=True)
    coverage=audit()
    sources={p:digest(p) for p in sorted(set(SOURCES+['eighth_p5.py','eighth_p5_cover.py']))}
    save(COVER,dict(state=8,prime=5,candidate=PIN,protocol=digest(PROTOCOL),sources=sources,**coverage))
    print(len(coverage['patches']),'pieces;',len(coverage['seams']),'seams;',len(coverage['vertices']),'vertices')


def run(order,workers):
    coverage=read(COVER)
    assert digest(CANDIDATE)==coverage['candidate']==PIN and coverage['protocol']==digest(PROTOCOL)
    assert all(digest(p)==h for p,h in coverage['sources'].items())
    replay=audit()
    assert all(coverage[k]==v for k,v in replay.items())
    bits,tiles=(256,1) if order=='x' else (384,2)
    folder=OUT/order
    folder.mkdir(parents=True,exist_ok=True)
    config=dict(coverage_hash=digest(COVER),order=order,bits=bits,x_tiles=tiles,tolerance='1e-16')
    config_path=folder/'config.json'
    if config_path.exists() and read(config_path)!=config:
        raise ValueError('Saved configuration differs')
    save(config_path,config)
    tag=digest(config_path)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs={}
        for p in coverage['patches']:
            file=folder/(p['name']+'.json')
            if not file.exists():
                job=pool.submit(integrate_patch,p,order,bits,tiles)
                jobs[job]=file
        for job in as_completed(jobs):
            row=job.result()
            save(jobs[job],dict(**row,config=tag))
            print(order,row['patch']['name'],row['display'],flush=True)
    paths=[folder/(p['name']+'.json') for p in coverage['patches']]
    rows=[read(path) for path in paths]
    for p,row in zip(coverage['patches'],rows):
        assert (row['config'],row['order'],row['bits'],row['x_tiles'],row['patch'])==(tag,order,bits,tiles,p)
    ctx.prec=1024
    u,res,mu,cap=polynomial(read(CANDIDATE),STATE_INDEX)
    products=[u*u,u*res,res*res]
    degrees=list(zip(*(v.degrees() for v in products)))
    method='recurrence' if order=='x' else 'hypergeometric'
    moments=Moments(cap,*(max(map(int,ds)) for ds in degrees),method)
    norm,cross,energy=[moments.integrate(v) for v in products]
    assert norm>0
    rho=arb(mu)+cross/norm
    variance=energy/norm-(cross/norm)**2
    w=read(WITNESS)
    prediction=read(PRED)
    assert w['candidate_sha256']==PIN and w['counted_from']==digest(PRED) and w['state']==8
    gap=min((rho-arb(qtext(prediction['seventh'][1]))).lower(),
            (arb(qtext(prediction['ninth_strict_lower']))-rho).lower())
    t=variance/gap**2
    assert gap>0 and variance>0 and 0<t<1
    ql,qh=[sum(arb(qpair(r[k])) for r in rows)/(arb(5).sqrt()*norm) for k in ('lower','upper')]
    def bounds(v):
        return [dyadic(v.lower()),dyadic(v.upper())]
    save(folder/'expectation.json',dict(config=tag,patch_hashes=[digest(p) for p in paths],
        method=method,moment_precision_bits=ctx.prec,norm=bounds(norm),rho=bounds(rho),
        variance=bounds(variance),gap_lower=dyadic(gap),projection_squared_upper=dyadic(t.upper()),
        expectation=[dyadic(ql.lower()),dyadic(qh.upper())],witness_hash=digest(WITNESS),prediction_hash=digest(PRED)))
    print(order,'completed',flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('geometry','x','t'))
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    if args.action=='geometry':
        prepare()
    else:
        run(args.action,args.workers)
