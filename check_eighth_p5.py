"""Certify the whole-domain prime-5 coefficient, then compare all three primes."""
import argparse
from fractions import Fraction as F
from math import isqrt
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import legval2d
from scipy.special import roots_legendre

from certify_quasimode import arb, ctx, outward_decimal, qtext
from certify_isolation import dyadic
from flint import acb
from certify_odd_prime import digest, height, save
from check_odd_prime import coordinates, rational, read
from check_eighth_full import overlap
from eighth_full_prime import CANDIDATE, INPUT, PIN, STATE_INDEX
from eighth_p5 import COVER, OUT, PRED, PROTOCOL, WITNESS
from eighth_p5_cover import audit
from maass_experiment import pullback
from spectral_audit.heat_and_hecke import budget, exp_negative, trace_inputs, weighted_checks


def run_bounds(order, coverage):
    directory=OUT/order
    bits,tiles=(256,1) if order=='x' else (384,2)
    config=read(directory/'config.json')
    result=read(directory/'expectation.json')
    assert config==dict(coverage_hash=digest(COVER),order=order,bits=bits,x_tiles=tiles,tolerance='1e-16')
    assert result['config']==digest(directory/'config.json')
    assert result['witness_hash']==digest(WITNESS) and result['prediction_hash']==digest(PRED)
    assert result['moment_precision_bits']==1024
    assert result['method']==('recurrence' if order=='x' else 'hypergeometric')
    assert len(result['patch_hashes'])==len(coverage['patches'])
    records={}
    for p,h in zip(coverage['patches'],result['patch_hashes']):
        path=directory/(p['name']+'.json')
        row=read(path)
        assert digest(path)==h and row['config']==result['config']
        assert (row['patch'],row['bits'],row['x_tiles'],row['order'])==(p,bits,tiles,order)
        lo,hi=[rational(row[k]) for k in ('lower','upper')]
        assert lo<=hi
        records[p['name']]=(lo,hi)
    for pair in coverage['reciprocal_pairs']:
        inverse_sum=tuple(sum(records[n][k] for n in pair['direct']) for k in (0,1))
        assert overlap(records[pair['up']],inverse_sum)
    q=tuple(map(rational,result['expectation']))
    norm=tuple(map(rational,result['norm']))
    lo,hi=(sum(iv[k] for iv in records.values()) for k in (0,1))
    assert 0<norm[0]<=norm[1] and q[0]<q[1]
    # Signed squaring x*|x| is increasing on the entire real line. Test both
    # norm endpoints so the exact normalization also covers negative numerators.
    for n in norm:
        left,right=q[0]*n,q[1]*n
        assert 5*left*abs(left)<=lo*abs(lo)
        assert hi*abs(hi)<=5*right*abs(right)
    return records,q,norm,rational(result['projection_squared_upper'])


def area_check(coverage):
    """Integrate the constant observable separately on every chart."""
    ctx.prec=256
    areas={}
    details={}
    totals=[]
    tol=arb('1e-32')
    for p in coverage['patches']:
        lo,hi=[tuple(map(qtext,p[k])) for k in ('low','high')]
        l,r=map(qtext,p['x'])
        def density(x, flag):
            return 1/height(lo,x)-1/height(hi,x)
        value=acb.integral(density,acb(l),acb(r),abs_tol=tol,rel_tol=tol)
        assert value.is_finite() and value.imag.contains(0) and value.real>0
        area=value.real
        term=p['term']
        areas[term]=areas.get(term,arb(0))+area
        details[p['name']]=[dyadic(area.lower()),dyadic(area.upper())]
    for term,area in areas.items():
        expected=arb.pi()/6-arb(5 if term=='up' else 1)/14
        assert area.overlaps(expected) and area.rad()<arb('1e-27')
        totals.append(dict(term=term,area=[dyadic(area.lower()),dyadic(area.upper())],
                           expected=[dyadic(expected.lower()),dyadic(expected.upper())]))
    return dict(bits=256,patches=details,totals=totals)


def certify():
    coverage=read(COVER)
    assert coverage['state']==8 and coverage['prime']==5
    assert coverage['candidate']==digest(CANDIDATE)==PIN and coverage['protocol']==digest(PROTOCOL)
    assert all(digest(p)==h for p,h in coverage['sources'].items())
    for key,value in audit().items():
        assert coverage[key]==value
    save(OUT/'area_check.json',area_check(coverage))
    (rx,qx,nx,tx),(rt,qt,nt,tt)=[run_bounds(order,coverage) for order in ('x','t')]
    assert rx.keys()==rt.keys() and all(overlap(rx[k],rt[k]) for k in rx)
    assert overlap(qx,qt) and overlap(nx,nt)
    w=read(WITNESS)
    assert w['candidate_sha256']==PIN and w['counted_from']==digest(PRED) and w['state']==8
    ql,qh=min(qx[0],qt[0]),max(qx[1],qt[1])
    leakage=max(tx,tt,*(rational(c['projection_squared_upper']) for c in w['checks']))
    scale=10**24
    M=F(1+isqrt(36*scale**2//5),scale)
    assert 0<leakage<1 and -M<ql<=qh<M and 5*M*M>=36
    lo=(ql-M*leakage)/(1-leakage)
    hi=(qh+M*leakage)/(1-leakage)
    iv=[outward_decimal(lo,15),outward_decimal(hi,15,True)]
    assert F(iv[0])<=lo<=hi<=F(iv[1])
    record=dict(state=8,prime=5,candidate_hash=PIN,witness_hash=digest(WITNESS),
        coverage_hash=digest(COVER),area_check_hash=digest(OUT/'area_check.json'),verifier_hash=digest('check_eighth_p5.py'),
        runs={o:digest(OUT/o/'expectation.json') for o in ('x','t')},cross_order_overlaps=len(rx),
        reciprocal_checks_per_order=len(coverage['reciprocal_pairs']),expectation_exact=[str(ql),str(qh)],
        expectation_width=str(qh-ql),squared_leakage_upper=str(leakage),operator_norm_upper=str(M),
        coefficient_exact=[str(lo),str(hi)],coefficient_interval=iv,coefficient_width=str(F(iv[1])-F(iv[0])))
    save(OUT/'certificate.json',record)
    print('Whole-domain a_5',iv,'width',float(F(iv[1])-F(iv[0])),flush=True)


def independent_checks(patches,records,center):
    data=read(CANDIDATE)
    trial=data['states'][STATE_INDEX]
    coeff=np.array(trial['coefficients']).reshape(data['nx'],data['ny'])
    assert all(F(float(a))==rational(b) for a,b in zip(coeff.flat,trial['coefficient_rationals']))
    cap=float(data['Y'])
    bottom=float(F(data['y_basis_bottom']))

    def value(z):
        x,y=z.real,z.imag
        polynomial=legval2d(4*x-1,(2*y-cap-bottom)/(cap-bottom),coeff)
        return np.where(y<=cap,x*(.5-x)*(x*x+y*y-1)*(cap-y)**2*polynomial,0.)

    def reduce(term,z):
        w=5*z if term=='up' else (z+term)/5
        return pullback(w.ravel()).reshape(z.shape)

    seed=20261201085
    rng=np.random.default_rng(seed)
    points={}
    errors=[]
    for p in patches:
        left,right=map(lambda v:float(F(v)),p['x'])
        x=rng.uniform(left,right,320)
        y,_=coordinates(p,x,rng.random(320))
        z=x+1j*y
        w=reduce(p['term'],z)
        a,b,c,d=p['matrix']
        errors.append(float(np.max(abs((a*z+b)/(c*z+d)-w))))
        assert np.all(np.sign(w.real)==p['sign']) and np.max(w.imag)<=cap
        points[p['name']]=z
    assert max(errors)<1e-12
    for name,lo,hi in [('zero_source',7,10),('zero_upward',7/5,7)]:
        z=rng.uniform(0,.5,256)+1j*rng.uniform(lo,hi,256)
        w=reduce('up',z) if name=='zero_upward' else z
        assert np.all(value(abs(w.real)+1j*w.imag)==0)
        points[name]=z
    np.savez(OUT/'holdout_points.npz',**points)
    grids=[]
    for nx,nt in [(65,93),(91,133)]:
        sx,wx=roots_legendre(nx)
        st,wt=roots_legendre(nt)
        t=(st[None,:]+1)/2
        weights=wx[:,None]*wt[None,:]
        terms={}
        for p in patches:
            l,r=map(lambda v:float(F(v)),p['x'])
            x=l+(sx[:,None]+1)*(r-l)/2
            y,jac=coordinates(p,x,t)
            z=x+1j*y
            w=reduce(p['term'],z)
            product=value(z)*np.sign(w.real)*value(abs(w.real)+1j*w.imag)
            terms[p['name']]=float(np.sum(weights*((r-l)/4)*jac/y**2*product))
        x=(sx[:,None]+1)/4
        g=np.sqrt(1-x*x)
        y=g+(cap-g)*t
        mass=float(np.sum(weights*(cap-g)/(8*y*y)*value(x+1j*y)**2))
        estimate=sum(terms.values())/(np.sqrt(5)*mass)
        err=max(abs(v-float(sum(records[k])/2)) for k,v in terms.items())
        assert err<1e-10 and abs(mass-1)<1e-10 and abs(estimate-center)<1e-10
        grids.append(dict(orders=[nx,nt],mass=mass,expectation=estimate,raw_terms=terms,max_patch_error=err))
    return dict(seed=seed,interior_points=320*len(patches),zero_region_points=512,
                largest_coordinate_error=max(errors),grids=grids)


def compare():
    cert_path=OUT/'certificate.json'
    cert=read(cert_path)
    assert cert['verifier_hash']==digest('check_eighth_p5.py') and cert['coverage_hash']==digest(COVER)
    assert all(digest(OUT/o/'expectation.json')==h for o,h in cert['runs'].items())
    coverage=read(COVER)
    records=run_bounds('x',coverage)[0]
    ql,qh=map(F,cert['expectation_exact'])
    checks=independent_checks(coverage['patches'],records,float((ql+qh)/2))
    previous=Path('results_eighth_p3/eight_state_summary.json')
    local_path=INPUT/'local_coefficients.json'
    table=read(previous)
    local=read(local_path)
    assert local['prime_order']==table['prime_order']==[2,3,5]
    assert table['eighth_local_hash']==digest(local_path) and local['witness_hash']==digest(WITNESS)
    baseline=local['intervals'][2]
    assert baseline==table['coefficient_intervals'][7][2] and [8,5] not in table['whole_domain']
    f=table['eighth_fourier_holdout']['coefficients'][2]
    lo,hi=map(F,cert['coefficient_interval'])
    a,b=map(F,baseline)
    report=dict(certificate_hash=digest(cert_path),local_file=str(local_path),local_hash=digest(local_path),
        previous_table_hash=digest(previous),local_interval=baseline,local_width=str(b-a),
        strict_containment=a<lo<=hi<b,width_ratio=str((b-a)/(hi-lo)),improvement=float((b-a)/(hi-lo)),
        fourier_estimate=f,fourier_inside=lo<=F(f)<=hi,
        fourier_minus_trial_center=float(F(f)-(ql+qh)/2),fourier_above_lower=float(F(f)-lo),
        fourier_below_upper=float(hi-F(f)),independent_checks=checks)
    save(OUT/'comparison.json',report)
    assert max(a,lo)<=min(b,hi),'Conflicting certificates'
    table['coefficient_intervals'][7][2]=cert['coefficient_interval']
    table['whole_domain'].append([8,5])
    # Bind the three full-domain results to the same state, and give the
    # comparisons for the complete signature in a single, directly readable file.
    signature=[]
    paths=[Path('results_eighth_full/certificate.json'),Path('results_eighth_p3/certificate.json'),cert_path]
    for i,(p,path) in enumerate(zip((2,3,5),paths)):
        current=read(path)
        if p!=5:
            assert digest(path)==table[f'eighth_full_prime{p}_hash']
        assert (current['state'],current['prime'],current['candidate_hash'],current['witness_hash'])==(8,p,PIN,digest(WITNESS))
        iv=current['coefficient_interval']
        assert iv==table['coefficient_intervals'][7][i]
        l,h=map(F,iv)
        before,after=map(F,local['intervals'][i])
        estimate=table['eighth_fourier_holdout']['coefficients'][i]
        signature.append(dict(prime=p,whole_domain_interval=iv,local_interval=local['intervals'][i],
            width=str(h-l),strict_local_containment=before<l<=h<after,fourier_estimate=estimate,
            fourier_inside=l<=F(estimate)<=h,certificate=str(path),sha256=digest(path)))
    save(OUT/'state_eight_signature.json',dict(state=8,eigenvalue_interval=read(WITNESS)['lambda_interval'],
         candidate_hash=PIN,witness_hash=digest(WITNESS),coefficients=signature))
    traces,_=trace_inputs()
    all_checks=weighted_checks(traces,table)
    save(OUT/'weighted_traces.json',all_checks)
    tail=budget(traces,table['eigenvalue_intervals'],16)[1]
    assert 0<tail<exp_negative(F('459.26')/16)[0]
    table.update(previous_table_before_prime5=str(previous),previous_table_before_prime5_hash=digest(previous),
        eighth_full_prime5_hash=digest(cert_path),prime5_comparison_hash=digest(OUT/'comparison.json'),
        weighted_trace_data_hash=digest(OUT/'weighted_traces.json'),post_witness_count_through='459.26',
        state_eight_signature_hash=digest(OUT/'state_eight_signature.json'))
    save(OUT/'eight_state_summary.json',table)
    print('Inside local bound',report['strict_containment'],'ratio',report['improvement'],
          'Fourier',f,'inside',report['fourier_inside'],flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('certify','compare'))
    args=parser.parse_args()
    if args.action=='certify':
        certify()
    else:
        compare()
