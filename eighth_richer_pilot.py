"""Single prime-2 pilot using the verified residual fit and the archived height-7 partition."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction as F
from pathlib import Path
import argparse

import eighth_full_prime as kernel
from check_eighth_full import geometry_audit, overlap
from check_odd_prime import rational, read
from certify_odd_prime import digest, save
from certify_quasimode import arb, ctx, fmpq, fmpq_mpoly_ctx, fraction_of_exact_arb, outward_decimal, polynomial, qtext
from eighth_residual_fit import FIT
from eighth_richer_trial import OUT

PILOT=OUT/'prime2'
COMPARE=OUT/'residual_fit_comparison.json'
PROTOCOL=Path('eighth_richer_pilot_protocol.txt')
PIN='05cf15785568cfd6228b118f06ee57df11c40ae1363f8ef2a17a9ad48144181e'
CONFIG=PILOT/'config.json'
CASES=(('x',256,1),('t',384,2))


def configuration():
    comparison=read(COMPARE)
    assert comparison['prime2_pilot_eligible'] and comparison['richer']['sha256']==digest(FIT)==PIN
    audit=geometry_audit()
    assert audit==read(kernel.OUT/'coverage.json')
    data=read(FIT)
    u,_,_,cap=polynomial(data,7)
    x,y=fmpq_mpoly_ctx.get(('x','y'),'lex').gens()
    X,Y=4*x-1,(2*y-cap-qtext(data['y_basis_bottom']))/(cap-qtext(data['y_basis_bottom']))
    interior=0*x
    for row in reversed(kernel.power_rows(data)):
        poly=0*y
        for c in reversed(row.coeffs()): poly=poly*Y+c
        interior=interior*X+poly
    assert u==x*(fmpq(1,2)-x)*(x*x+y*y-1)*(cap-y)**2*interior and cap==7
    return dict(prime=2,candidate=PIN,comparison=digest(COMPARE),protocol=digest(PROTOCOL),
                geometry=digest(kernel.OUT/'coverage.json'),patches=audit['patches'],orders=CASES,
                sources={p:digest(p) for p in [*kernel.SOURCES,'check_eighth_full.py','eighth_richer_pilot.py']})


def integrate(patch, order, bits, tiles):
    # This function runs in a private worker process. The historical kernel's
    # sole trial input is a module-level path. Point it at the pinned fit here.
    assert digest(FIT)==PIN
    kernel.CANDIDATE=FIT
    result=kernel.integrate_patch(patch,order,bits,tiles)
    return dict(**result,candidate_sha256=PIN)


def datafile(order,i):return PILOT/f'{order}_{i:02d}.json'


def run():
    PILOT.mkdir(exist_ok=True)
    config=configuration()
    config['orders']=[list(x) for x in CASES]
    if CONFIG.exists(): assert read(CONFIG)==config
    save(CONFIG,config)
    tag=digest(CONFIG)
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs={}
        for order,bits,tiles in CASES:
            for i,p in enumerate(config['patches']):
                path=datafile(order,i)
                if not path.exists(): jobs[pool.submit(integrate,p,order,bits,tiles)]=path
        for job in as_completed(jobs):
            path=jobs[job];save(path,dict(**job.result(),config=tag));print(path,flush=True)


def certify():
    config=read(CONFIG); replay=configuration(); replay['orders']=[list(x) for x in CASES]; assert config==replay
    fit=read(COMPARE)['richer']; ctx.prec=1024
    intervals={}; orders={}; hashes={}
    for order,bits,tiles in CASES:
        rows=[]
        for i,p in enumerate(config['patches']):
            path=datafile(order,i); row=read(path); hashes[path.name]=digest(path)
            assert (row['config'],row['candidate_sha256'],row['patch'],row['order'],row['bits'],row['x_tiles'])==(digest(CONFIG),PIN,p,order,bits,tiles)
            l,h=[rational(row[k]) for k in ['lower','upper']]; assert l<=h; rows.append((l,h))
        intervals[order]=rows
        assert all(overlap(rows[a],rows[b]) for a,b in [(0,5),(1,8),(3,7)])
        lo,hi=[sum(v[j] for v in rows) for j in (0,1)]; assert 0<lo<=hi
        nl,nh=map(F,fit['hull']['norm']); assert 0<nl<=nh
        ql=fraction_of_exact_arb((arb(qtext(lo))/(arb(2).sqrt()*arb(qtext(nh)))).lower())
        qh=fraction_of_exact_arb((arb(qtext(hi))/(arb(2).sqrt()*arb(qtext(nl)))).upper())
        assert 0<ql<=qh and 2*(ql*nh)**2<=lo**2<=hi**2<=2*(qh*nl)**2
        orders[order]=(ql,qh)
    assert all(overlap(a,b) for a,b in zip(intervals['x'],intervals['t'])) and overlap(*orders.values())
    ql,qh=min(v[0] for v in orders.values()),max(v[1] for v in orders.values())
    t=F(fit['squared_leakage_upper']); M=F('2.121320343559643'); assert M*M>F(9,2) and -M<ql<=qh<M and 0<t<1
    l,h=(ql-M*t)/(1-t),(qh+M*t)/(1-t)
    endpoints=[outward_decimal(l,18),outward_decimal(h,18,True)]
    result=dict(state=8,prime=2,config_hash=digest(CONFIG),patch_hashes=hashes,candidate_hash=PIN,
                projection_source=digest(COMPARE), squared_leakage_upper=str(t),operator_norm_upper=str(M),
                expectation_intervals={k:list(map(str,v)) for k,v in orders.items()},expectation_width=str(qh-ql),
                coefficient_exact=list(map(str,(l,h))),coefficient_interval=endpoints)
    save(PILOT/'certificate.json',result);print('Pilot enclosure',endpoints,flush=True)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run with assertions enabled')
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['run','certify']);arg=parser.parse_args()
    if arg.action=='run':run()
    else:certify()
