"""Verify exact tiling, each integration order and the transfer to a_5."""
from fractions import Fraction as F
from math import isqrt

from certify_odd_prime import digest,save
from certify_quasimode import outward_decimal
from check_eighth_richer_p3 import intersection,interval_sum
from check_eighth_richer_p5 import normalized
from check_odd_prime import rational,read
from eighth_height8_hecke import CONFIG,DEST,FIT,SCREEN,configuration,jobpath,split_shape


def verify():
    cfg=read(CONFIG)
    assert cfg==configuration()
    tag=digest(CONFIG)
    screen=read(SCREEN)
    assert cfg['screen_hash']==digest(SCREEN) and cfg['trial_hash']==digest(FIT)
    geom=cfg['geometry']
    scale=10**80
    n=isqrt(5*scale**2)
    root=[F(n,scale),F(n+1,scale)]
    assert root[0]**2<5<root[1]**2
    norm=list(map(F,screen['hull']['norm']))
    t=F(screen['squared_leakage_upper'])
    assert 0<t<=F('1.02e-14') and norm[0]>0
    sums,by_piece,pairs,hashes={},{},{},{}
    for order in ('x','t'):
        rows={}
        for p in geom['patches']:
            name=p['name']
            nx,nt=split_shape(name,order)
            l,r=map(F,p['x'])
            parts=[]
            for i in range(nx):
                for j in range(nt):
                    path=jobpath(order,name,i,j)
                    rec=read(path)
                    assert (rec['config_hash'],rec['trial_hash'],rec['name'],rec['i'],rec['j'],rec['order'])==(tag,cfg['trial_hash'],name,i,j,order)
                    assert rec['bits']==(288 if order=='x' else 384)
                    assert list(map(F,rec['x']))==[l+(r-l)*i/nx,l+(r-l)*(i+1)/nx]
                    assert list(map(F,rec['t']))==[F(j,nt),F(j+1,nt)]
                    v=[rational(rec[k]) for k in ('lower','upper')]
                    assert v[0]<=v[1]
                    parts.append(v)
                    hashes[str(path.relative_to(DEST))]=digest(path)
            rows[name]=interval_sum(parts)
        assert len(rows)==43
        sums[order]=normalized(interval_sum(rows.values()),norm,root)
        by_piece[order]=rows
        pairs[order]={}
        for group in geom['reciprocal_pairs']:
            common=intersection(rows[group['up']],interval_sum(rows[k] for k in group['direct']))
            pairs[order][group['up']]=list(map(str,common))
        assert len(pairs[order])==5
    pieces={k:list(map(str,intersection(v,by_piece['t'][k]))) for k,v in by_piece['x'].items()}
    intersection(sums['x'],sums['t'])
    M=6/root[0]
    ql=min(v[0] for v in sums.values())
    qh=max(v[1] for v in sums.values())
    assert 5*M*M>=36 and -M<ql<=qh<M
    lo,hi=(ql-M*t)/(1-t),(qh+M*t)/(1-t)
    dec=[outward_decimal(lo,20),outward_decimal(hi,20,True)]
    assert F(dec[0])<=lo<=hi<=F(dec[1])
    save(DEST/'certificate.json',dict(state=8,prime=5,trial_hash=cfg['trial_hash'],height=8,
         verifier_hash=digest(__file__),screen_hash=digest(SCREEN),config_hash=tag,tile_hashes=hashes,
         candidate=str(FIT),coefficient_interval=dec,coefficient_exact=list(map(str,(lo,hi))),
         coefficient_width=str(F(dec[1])-F(dec[0])),squared_leakage_upper=str(t),
         expectation_by_order={k:list(map(str,v)) for k,v in sums.items()},hull=list(map(str,(ql,qh))),
         signed_raw_by_order={o:{k:list(map(str,v)) for k,v in d.items()} for o,d in by_piece.items()},
         intersections=pieces,reciprocal_intersections=pairs,projection_width=str(2*M*t/(1-t)),
         quadrature_width=str((qh-ql)/(1-t)),operator_norm_upper=str(M)))
    print('Certified',dec,'width',float(F(dec[1])-F(dec[0])),flush=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions.')
    verify()
