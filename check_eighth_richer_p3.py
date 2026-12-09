"""Verify the richer-trial prime-3 integrals and transfer their expectation to the eigenspace."""
import argparse
from fractions import Fraction as F
from math import isqrt

from certify_isolation import dyadic
from certify_odd_prime import digest, height, save
from certify_quasimode import arb, ctx, outward_decimal, qtext
from flint import acb
from check_odd_prime import rational, read
from eighth_richer_p3 import CASES, COMPARE, CONFIG, FIT, OUT, PIN, configuration, patchfile
from eighth_richer_trial import PRED, certify as spectral_certificate, predict


def intersection(a,b):
    lo,hi=max(a[0],b[0]),min(a[1],b[1]); assert lo<=hi, (a,b)
    return lo,hi


def interval_sum(intervals):
    values=list(intervals)
    return sum(v[0] for v in values),sum(v[1] for v in values)


def setup_checks():
    config=read(CONFIG); assert config==configuration()
    witness=read(COMPARE); forecast=read(PRED)
    assert digest(PRED)==witness['forecast_hash'] and forecast==predict()
    fit=spectral_certificate(FIT,forecast); assert fit==witness['richer']
    # Integrate the area alone by doing the inner y primitive analytically.
    # Compare the summed areas with the exact area of each capped sheet.
    ctx.prec=256
    areas={}; sums={}; tol=arb('1e-32')
    for patch in config['geometry']['patches']:
        low,high=[tuple(map(qtext,patch[key])) for key in ('low','high')]
        left,right=map(qtext,patch['x'])
        def density(x,analytic):return 1/height(low,x)-1/height(high,x)
        result=acb.integral(density,acb(left),acb(right),abs_tol=tol,rel_tol=tol)
        assert result.is_finite() and result.imag.contains(0) and result.real>0
        term=patch['term']; sums[term]=sums.get(term,arb(0))+result.real
        areas[patch['name']]=[dyadic(result.real.lower()),dyadic(result.real.upper())]
    totals=[]
    for term,total in sums.items():
        expected=arb.pi()/6-arb(3 if term=='up' else 1)/14
        assert total.overlaps(expected) and total.rad()<arb('1e-27')
        totals.append(dict(term=term,area=[dyadic(total.lower()),dyadic(total.upper())],
                           analytic=[dyadic(expected.lower()),dyadic(expected.upper())]))
    assert len(areas)==19 and len(totals)==4
    setup=dict(config_hash=digest(CONFIG),witness_hash=digest(COMPARE),candidate_hash=PIN,
               replayed_moments={k:v['bits'] for k,v in fit['checks'].items()},norm=fit['hull']['norm'],
               squared_leakage_upper=fit['squared_leakage_upper'],areas=areas,totals=totals)
    return config,setup


def normalized(raw,norm,root):
    denoms=[n*s for n in norm for s in root]; assert min(denoms)>0
    corners=[v/d for v in raw for d in denoms]
    lo,hi=min(corners),max(corners)
    for n in norm:
        l,h=lo*n,hi*n
        assert 3*l*abs(l)<=raw[0]*abs(raw[0]) and raw[1]*abs(raw[1])<=3*h*abs(h)
    return lo,hi


def certify():
    config,setup=setup_checks(); tag=digest(CONFIG)
    area_path=OUT/'area_and_moments.json'; save(area_path,setup)
    scale=10**70; floor=isqrt(3*scale**2); root=[F(floor,scale),F(floor+1,scale)]
    assert root[0]**2<3<root[1]**2
    norm=list(map(F,setup['norm'])); patches=config['geometry']['patches']; orders={}; rows={}; hashes={}; groups={}
    for order,bits,tiles in CASES:
        data={}
        for p in patches:
            path=patchfile(order,p); rec=read(path); hashes[str(path.relative_to(OUT))]=digest(path)
            assert (rec['config'],rec['candidate_sha256'],rec['patch'],rec['order'],rec['bits'],rec['x_tiles'])==(tag,PIN,p,order,bits,tiles)
            assert rec['calls']>0
            lo,hi=[rational(rec[k]) for k in ('lower','upper')]; assert lo<=hi
            data[p['name']]=(lo,hi)
        assert len(data)==len(patches)==19
        raw=interval_sum(data.values());orders[order]=normalized(raw,norm,root);rows[order]=data
        groups[order]=[]
        for pair in config['reciprocal_groups']:
            down=interval_sum(data[k] for k in pair['direct'])
            common=intersection(data[pair['up']],down)
            groups[order].append(dict(**pair,direct_sum=list(map(str,down)),overlap=list(map(str,common))))
    overlaps={key:list(map(str,intersection(rows['x'][key],rows['t'][key]))) for key in rows['x']}
    intersection(orders['x'],orders['t'])
    ql=min(pair[0] for pair in orders.values()); qh=max(pair[1] for pair in orders.values())
    t=F(setup['squared_leakage_upper']); M=4/root[0]
    assert 3*M**2>=16 and 0<t<1 and -M<ql<=qh<M
    lo,hi=(ql-M*t)/(1-t),(qh+M*t)/(1-t)
    coeff=[outward_decimal(lo,18),outward_decimal(hi,18,True)]
    assert F(coeff[0])<=lo<=hi<=F(coeff[1])
    cert=dict(state=8,prime=3,trial_hash=PIN,config_hash=tag,verifier_hash=digest(__file__),
              witness_hash=digest(COMPARE),area_and_moments_hash=digest(area_path),patch_hashes=hashes,
              pairwise_overlaps=overlaps,reciprocal_checks=groups,sqrt3_interval=list(map(str,root)),
              expectation_by_order={k:list(map(str,v)) for k,v in orders.items()},expectation_hull=list(map(str,(ql,qh))),
              expectation_width=str(qh-ql),operator_norm_upper=str(M),squared_leakage_upper=str(t),
              width_from_projection=str(2*M*t/(1-t)),width_from_quadrature=str((qh-ql)/(1-t)),
              coefficient_exact=list(map(str,(lo,hi))),coefficient_interval=coeff,
              coefficient_width=str(F(coeff[1])-F(coeff[0])))
    save(OUT/'certificate.json',cert); print('Certificate',coeff,'width',float(F(cert['coefficient_width'])),flush=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['setup','certify']);action=parser.parse_args().action
    if action=='setup':
        _,setup=setup_checks();save(OUT/'area_and_moments.json',setup);print('Both moment methods and all four analytic areas matched.')
    else:certify()
