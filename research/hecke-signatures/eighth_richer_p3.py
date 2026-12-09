"""Whole-domain prime 3 for the residual-minimized eighth state, independent of Fourier data."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction as F
from pathlib import Path

from certify_odd_prime import digest, save
from certify_quasimode import fmpq, fmpq_mpoly_ctx, polynomial, qtext
from check_eighth_p3 import seam_records
from check_odd_prime import edges, read
from eighth_full_prime import SOURCES, power_rows
from eighth_p3_cover import audit
from eighth_richer_pilot import CASES, COMPARE, FIT, PIN, integrate
from eighth_richer_trial import OUT as RICHER
from odd_prime_cover import at, curve

OUT = RICHER/'prime3'
CONFIG = OUT/'configuration.json'
PROTOCOL = Path('eighth_richer_p3_protocol.txt')
WITNESS_PIN = '0f279a95a479a86fb300558272897c58509e9786ba211921bdffd59f2248fd3f'


def reciprocals(patches):
    groups = []
    for up in (p for p in patches if p['term']=='up'):
        a,b,c,d=up['matrix']; sign=up['sign']; shift=-b
        assert (a,c,d)==(3,0,1)
        l,r=map(F,up['x']); assert {sign*(3*l-shift),sign*(3*r-shift)}=={0,F(1,2)}
        term=(sign*shift)%3
        downward=[p for p in patches if p['term']==term and p['matrix']==[1,sign*shift,0,3]]
        downward.sort(key=lambda p:at(edges(p)[0],F(1,4)))
        lo=curve(0,-2*shift*sign,9-shift*shift)
        for p in downward:
            assert p['sign']==sign and p['x']==['0','1/2'] and edges(p)[0]==lo
            lo=edges(p)[1]
        assert downward and lo==curve(1,0,49)
        groups.append(dict(up=up['name'],direct=[p['name'] for p in downward]))
    assert len(groups)==3
    return groups


def configuration():
    assert digest(FIT)==PIN and digest(COMPARE)==WITNESS_PIN
    fit=read(COMPARE)['richer']; data=read(FIT)
    assert fit['sha256']==PIN and (data['nx'],data['ny'],fit['index'])==(22,60,7)
    u,_,_,cap=polynomial(data,7); assert cap==7
    x,y=fmpq_mpoly_ctx.get(('x','y'),'lex').gens(); bottom=qtext(data['y_basis_bottom'])
    sx,sy=4*x-1,(2*y-cap-bottom)/(cap-bottom)
    interior=0*x
    for row in reversed(power_rows(data)):
        poly=0*y
        for coefficient in reversed(row.coeffs()): poly=poly*sy+coefficient
        interior=interior*sx+poly
    assert u==x*(fmpq(1,2)-x)*(x*x+y*y-1)*(cap-y)**2*interior
    geometry=audit(); seams=seam_records(geometry)
    assert (len(geometry['patches']),len(seams),len(geometry['vertices']))==(19,18,45)
    paths=[*SOURCES,'eighth_richer_p3.py','check_eighth_p3.py','eighth_p3_cover.py','eighth_richer_pilot.py','eighth_richer_trial.py']
    return dict(state=8,prime=3,trial_hash=PIN,spectral_bound_hash=WITNESS_PIN,protocol_hash=digest(PROTOCOL),
                geometry=geometry,seams=seams,reciprocal_groups=reciprocals(geometry['patches']),power_basis_equal=True,
                orders=[list(c) for c in CASES],tolerance='1e-16',sources={p:digest(p) for p in paths})


def patchfile(order,patch):return OUT/order/(patch['name']+'.json')


def run(workers):
    config=configuration(); OUT.mkdir(exist_ok=True)
    if CONFIG.exists() and read(CONFIG)!=config: raise ValueError('Existing configuration differs')
    save(CONFIG,config); tag=digest(CONFIG)
    print('Verified geometry, exact polynomial and inverse groups.',flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs={}
        # Interleave orders so both methods start with fresh integrations.
        for patch in config['geometry']['patches']:
            for order,bits,tiles in CASES:
                path=patchfile(order,patch); path.parent.mkdir(exist_ok=True)
                if not path.exists(): jobs[pool.submit(integrate,patch,order,bits,tiles)]=path
        for future in as_completed(jobs):
            path=jobs[future]; save(path,dict(**future.result(),config=tag)); print(path,flush=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--workers',type=int,default=4)
    run(parser.parse_args().workers)
