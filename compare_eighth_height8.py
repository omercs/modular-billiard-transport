"""Post-certificate holdouts, exact source comparisons and 24-entry table update."""
import json
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import legval2d
from scipy.special import roots_legendre
from maass_experiment import pullback

from check_odd_prime import read,coordinates,rational
from certify_odd_prime import save,digest
from compare_eighth_richer_p3 import FOURIER,SEAL_PIN,point_comparison
from eighth_height8_hecke import DEST as OUT,CONFIG
from eighth_height8_trial import FIT as CANDIDATE
from check_eighth_height8 import SCREEN
from spectral_audit.heat_and_hecke import trace_inputs,weighted_checks,budget,exp_negative
STATE_INDEX=7
BASE=Path('results_eighth_richer/prime5')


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

    seed=2026120385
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
    for name,lo,hi in [('zero_source',cap,cap+3),('zero_upward',cap/5,cap)]:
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
    certfile=OUT/'certificate.json'
    cert=read(certfile)
    assert cert['verifier_hash']==digest('check_eighth_height8_hecke.py')
    assert cert['config_hash']==digest(CONFIG) and cert['screen_hash']==digest(SCREEN)
    assert all(digest(OUT/p)==tag for p,tag in cert['tile_hashes'].items())
    prev=read(BASE/'certificate.json')
    old=tuple(map(F,prev['coefficient_interval']))
    current=tuple(map(F,cert['coefficient_interval']))
    w=current[1]-current[0]
    center=sum(map(F,cert['hull']))/2
    table=read(BASE/'eight_state_summary.json')
    assert table['prime_order']==[2,3,5] and table['coefficient_intervals'][7][2]==prev['coefficient_interval']
    seal=read(FOURIER/'seal.json')
    assert digest(FOURIER/'seal.json')==SEAL_PIN and all(digest(FOURIER/k)==v for k,v in seal['files'].items())
    primary,=[r for r in read(FOURIER/'direct.json') if r['id']==seal['primary']=='direct_160_48']
    fourier=primary['estimate']['coefficients'][4]
    public=read(SCREEN.parent/'external_reference.json')
    assert public['level']=='1' and public['odd']=='1' and public['coefficients']['1']=='1.000000'
    eig=read(SCREEN)['eigenvalue_interval']
    tol=F(1,2*10**6)
    R=F(public['R'])
    assert (R-tol)**2+F(1,4)<=F(eig[0])<=F(eig[1])<=(R+tol)**2+F(1,4)
    for p,interval in zip(('2','3','5'),[*table['coefficient_intervals'][7][:2],cert['coefficient_interval']]):
        a=F(public['coefficients'][p])
        assert a-tol<=F(interval[0])<=F(interval[1])<=a+tol
    raw={k:tuple(map(F,v)) for k,v in cert['signed_raw_by_order']['x'].items()}
    diag=independent_checks(read(CONFIG)['geometry']['patches'],raw,float(center))
    result=dict(certificate_hash=digest(certfile),source_hash=digest(__file__),previous_interval=prev['coefficient_interval'],
                previous_certificate_hash=digest(BASE/'certificate.json'),interval=cert['coefficient_interval'],
                strict_nesting=old[0]<current[0]<=current[1]<old[1],width_ratio=str((old[1]-old[0])/w),
                tenfold_met=10*w<=old[1]-old[0],frozen_fourier=fourier,point_comparison=point_comparison(F(fourier),current),
                frozen_seal=SEAL_PIN,public_record_sha256=digest(SCREEN.parent/'external_reference.json'),
                public_checks='R, a2, a3 and a5 within displayed six-decimal rounding bins',diagnostics=diag,
                holdout_hash=digest(OUT/'holdout_points.npz'))
    save(OUT/'comparison.json',result)
    assert result['strict_nesting']
    table['coefficient_intervals'][7][2]=cert['coefficient_interval']
    table['eigenvalue_intervals'][7]=eig
    table['state_eight_coefficient_certificates'][2]=dict(prime=5,path=str(certfile),sha256=digest(certfile))
    traces,_=trace_inputs()
    checks=weighted_checks(traces,table)
    assert len(checks)==9 and all(F(x['intersection'][0])<=F(x['intersection'][1]) for x in checks)
    assert 0<budget(traces,table['eigenvalue_intervals'],16)[1]<exp_negative(F('459.26')/16)[0]
    save(OUT/'weighted_traces.json',checks)
    table.update(previous_table=str(BASE/'eight_state_summary.json'),previous_table_hash=digest(BASE/'eight_state_summary.json'),
                 changed_coefficient=[8,5],changed_eigenvalue=8,
                 sources={str(p):digest(p) for p in [SCREEN,certfile,OUT/'comparison.json',OUT/'weighted_traces.json']})
    save(OUT/'eight_state_summary.json',table)
    print('Width improvement',float(F(result['width_ratio'])),'tenfold goal',result['tenfold_met'],
          'Fourier inside',result['point_comparison']['inside'])


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions.')
    compare()
