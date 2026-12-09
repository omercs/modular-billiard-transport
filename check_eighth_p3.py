"""Certify prime 3 before opening the earlier numerical and local comparisons."""
import argparse
from fractions import Fraction as F
from math import isqrt

import numpy as np
from numpy.polynomial.legendre import legval2d
from scipy.special import roots_legendre

from certify_quasimode import outward_decimal
from certify_odd_prime import digest, save
from check_odd_prime import boundary, coordinates, edges, rational, read
from odd_prime_cover import at
from check_eighth_full import overlap
from eighth_full_prime import CANDIDATE, INPUT, PIN, STATE_INDEX
from eighth_p3 import COVER, OUT, PRED, PROTOCOL, WITNESS
from eighth_p3_cover import audit
from maass_experiment import pullback
from spectral_audit.heat_and_hecke import trace_inputs, weighted_checks


def run_bounds(order,patches):
    directory=OUT/order
    bits,tiles=(256,1) if order=='x' else (384,2)
    config=read(directory/'config.json')
    result=read(directory/'expectation.json')
    assert config==dict(coverage_hash=digest(COVER),order=order,bits=bits,x_tiles=tiles,tolerance='1e-16')
    assert result['config']==digest(directory/'config.json')
    assert result['witness_hash']==digest(WITNESS) and result['prediction_hash']==digest(PRED)
    assert len(result['patch_hashes'])==len(patches)
    records=[]
    for p,h in zip(patches,result['patch_hashes']):
        path=directory/(p['name']+'.json')
        row=read(path)
        assert digest(path)==h and row['config']==result['config']
        assert (row['patch'],row['bits'],row['x_tiles'],row['order'])==(p,bits,tiles,order)
        lo,hi=[rational(row[k]) for k in ('lower','upper')]
        assert lo<=hi
        records.append((lo,hi))
    # The three upward folds are inverse to the direct downward images. For
    # two folds the q=9 subdivision splits the inverse region into two pieces.
    pairs=[(0,[8]),(1,[17,18]),(2,[10,13])]
    for i,group in pairs:
        inverse_sum=tuple(sum(records[j][k] for j in group) for k in (0,1))
        assert overlap(records[i],inverse_sum)
    q=tuple(map(rational,result['expectation']))
    norm=tuple(map(rational,result['norm']))
    s=tuple(sum(rec[k] for rec in records) for k in (0,1))
    assert 0<norm[0]<=norm[1] and 0<q[0]<q[1] and s[0]>0
    assert 3*(q[0]*norm[1])**2<=s[0]**2 and s[1]**2<=3*(q[1]*norm[0])**2
    return records,q,norm,rational(result['projection_squared_upper'])


def seam_records(coverage):
    """Record the two sides, exact parameter range and identity on each seam."""
    patches=coverage['patches']
    names={p['name']:p for p in patches}
    seams=[]

    def record(left,right,edge,nodes):
        images=[(boundary(left,x,q),boundary(right,x,q)) for x,q in nodes]
        if all(a[0]==b[0] for a,b in images):
            kind='identical folded point and sign'
        else:
            assert all(a[1] and b[1] for a,b in images)
            kind='both images on Dirichlet walls'
        seams.append(dict(cells=[left['name'],right['name']],term=left['term'],
                          edge=edge,identity=kind))

    for slab in coverage['slabs']:
        l,r=map(F,slab['x'])
        cells=[names[name] for name in slab['chain']]
        for a,b in zip(cells,cells[1:]):
            high=edges(a)[1]
            assert high==edges(b)[0]
            nodes=[l+(r-l)*j/10 for j in range(1,10)]
            record(a,b,dict(x=slab['x'],q_polynomial=list(map(str,high))),[(x,at(high,x)) for x in nodes])
    for term in ('up',0,1,2):
        cells=[p for p in patches if p['term']==term]
        cuts=sorted({F(s) for p in cells for s in p['x']})
        for x in cuts[1:-1]:
            left=[p for p in cells if F(p['x'][0])<x<=F(p['x'][1])]
            right=[p for p in cells if F(p['x'][0])<=x<F(p['x'][1])]
            for a in left:
                for b in right:
                    if a==b:
                        continue
                    lo=max(at(edges(p)[0],x) for p in (a,b))
                    hi=min(at(edges(p)[1],x) for p in (a,b))
                    if lo<hi:
                        record(a,b,dict(x=str(x),q=[str(lo),str(hi)]),
                               [(x,lo+(hi-lo)*j/10) for j in range(1,10)])
    assert len(seams)==coverage['common_segments']
    return seams


def certify():
    coverage=read(COVER)
    assert coverage['candidate']==digest(CANDIDATE)==PIN and coverage['protocol']==digest(PROTOCOL)
    assert all(digest(p)==h for p,h in coverage['sources'].items())
    for k,v in audit().items():
        assert coverage[k]==v
    patches=coverage['patches']
    save(OUT/'boundary_segments.json',seam_records(coverage))
    checked=[run_bounds(order,patches) for order in ('x','t')]
    (rx,qx,nx,tx),(rt,qt,nt,tt)=checked
    assert all(overlap(a,b) for a,b in zip(rx,rt)) and overlap(qx,qt) and overlap(nx,nt)
    w=read(WITNESS)
    assert w['candidate_sha256']==PIN and w['counted_from']==digest(PRED) and w['state']==8
    ql,qh=min(qx[0],qt[0]),max(qx[1],qt[1])
    t=max(tx,tt,*(rational(c['projection_squared_upper']) for c in w['checks']))
    scale=10**24
    M=F(1+isqrt(16*scale**2//3),scale)
    assert 0<t<1 and -M<ql<qh<M and 3*M**2>=16
    lo,hi=(ql-M*t)/(1-t),(qh+M*t)/(1-t)
    iv=[outward_decimal(lo,15),outward_decimal(hi,15,True)]
    assert F(iv[0])<=lo<hi<=F(iv[1])
    result=dict(state=8,prime=3,candidate_hash=PIN,witness_hash=digest(WITNESS),
        coverage_hash=digest(COVER),seams_hash=digest(OUT/'boundary_segments.json'),verifier_hash=digest('check_eighth_p3.py'),
        runs={o:digest(OUT/o/'expectation.json') for o in ('x','t')},
        cross_order_overlaps=len(patches),reciprocal_groups_zero_based=[[0,[8]],[1,[17,18]],[2,[10,13]]],
        expectation_exact=[str(ql),str(qh)],expectation_width=str(qh-ql),
        squared_leakage_upper=str(t),operator_norm_upper=str(M),coefficient_exact=[str(lo),str(hi)],
        coefficient_interval=iv,coefficient_width=str(F(iv[1])-F(iv[0])))
    save(OUT/'certificate.json',result)
    print('Full-domain a_3',iv,'width',float(F(iv[1])-F(iv[0])),flush=True)


def independent_checks(patches,records,center):
    data=read(CANDIDATE)
    trial=data['states'][STATE_INDEX]
    coeff=np.array(trial['coefficients']).reshape(data['nx'],data['ny'])
    assert all(F(float(a))==rational(b) for a,b in zip(coeff.flat,trial['coefficient_rationals']))
    cap=float(data['Y'])
    bottom=float(F(data['y_basis_bottom']))
    def value(z):
        x,y=z.real,z.imag
        return np.where(y<=cap,x*(.5-x)*(x*x+y*y-1)*(cap-y)**2
                        *legval2d(4*x-1,(2*y-cap-bottom)/(cap-bottom),coeff),0.)
    def reduce(term,z):
        w=3*z if term=='up' else (z+term)/3
        return pullback(w.ravel()).reshape(z.shape)
    seed=20261201083
    rng=np.random.default_rng(seed)
    points={}
    discrepancies=[]
    for p in patches:
        a,b=map(lambda v:float(F(v)),p['x'])
        x=rng.uniform(a,b,320)
        y,_=coordinates(p,x,rng.random(320))
        z=x+1j*y
        w=reduce(p['term'],z)
        a,b,c,d=p['matrix']
        discrepancies.append(float(np.max(abs((a*z+b)/(c*z+d)-w))))
        assert np.all(np.sign(w.real)==p['sign']) and np.max(w.imag)<=cap
        points[p['name']]=z
    assert max(discrepancies)<1e-12
    for name,l,h in [('zero_source',7,10),('zero_upward',7/3,7)]:
        z=rng.uniform(0,.5,256)+1j*rng.uniform(l,h,256)
        w=reduce('up',z) if name=='zero_upward' else z
        assert np.all(value(abs(w.real)+1j*w.imag)==0)
        points[name]=z
    np.savez(OUT/'holdout_points.npz',**points)

    grids=[]
    for nx,nt in [(63,91),(89,129)]:
        sx,wx=roots_legendre(nx)
        st,wt=roots_legendre(nt)
        t=(st[None,:]+1)/2
        weights=wx[:,None]*wt[None,:]
        terms=[]
        for p in patches:
            a,b=map(lambda v:float(F(v)),p['x'])
            x=a+(sx[:,None]+1)*(b-a)/2
            y,jac=coordinates(p,x,t)
            z=x+1j*y
            w=reduce(p['term'],z)
            product=value(z)*np.sign(w.real)*value(abs(w.real)+1j*w.imag)
            terms.append(float(np.sum(weights*((b-a)/4)*jac/y**2*product)))
        x=(sx[:,None]+1)/4
        g=np.sqrt(1-x*x)
        y=g+(cap-g)*t
        mass=float(np.sum(weights*(cap-g)/(8*y*y)*value(x+1j*y)**2))
        estimate=sum(terms)/(np.sqrt(3)*mass)
        err=max(abs(a-float(sum(b)/2)) for a,b in zip(terms,records))
        assert err<1e-10 and abs(mass-1)<1e-10 and abs(estimate-center)<1e-10
        grids.append(dict(orders=[nx,nt],mass=mass,expectation=estimate,raw_terms=terms,max_patch_error=err))
    return dict(seed=seed,interior_points=320*len(patches),zero_region_points=512,
                largest_coordinate_error=max(discrepancies),grids=grids)


def compare():
    cert_path=OUT/'certificate.json'
    cert=read(cert_path)
    assert cert['verifier_hash']==digest('check_eighth_p3.py') and cert['coverage_hash']==digest(COVER)
    assert all(digest(OUT/o/'expectation.json')==h for o,h in cert['runs'].items())
    patches=read(COVER)['patches']
    records=run_bounds('x',patches)[0]
    ql,qh=map(F,cert['expectation_exact'])
    checks=independent_checks(patches,records,float((ql+qh)/2))
    # Open the original comparisons only after the certified interval exists.
    previous=OUT.parent/'results_eighth_full'/'eight_state_summary.json'
    local_path=INPUT/'local_coefficients.json'
    table=read(previous)
    local=read(local_path)
    assert table['prime_order']==local['prime_order']==[2,3,5]
    assert table['eighth_local_hash']==digest(local_path) and local['witness_hash']==digest(WITNESS)
    baseline=local['intervals'][1]
    assert baseline==table['coefficient_intervals'][7][1] and [8,3] not in table['whole_domain']
    f=table['eighth_fourier_holdout']['coefficients'][1]
    lo,hi=map(F,cert['coefficient_interval'])
    a,b=map(F,baseline)
    report=dict(certificate_hash=digest(cert_path),local_file=str(local_path),local_hash=digest(local_path),
        previous_table_hash=digest(previous),local_interval=baseline,local_width=str(b-a),
        strict_containment=a<lo<hi<b,width_ratio=str((b-a)/(hi-lo)),improvement=float((b-a)/(hi-lo)),
        fourier_estimate=f,fourier_inside=lo<=F(f)<=hi,
        fourier_minus_trial_center=float(F(f)-(ql+qh)/2),fourier_above_lower=float(F(f)-lo),
        fourier_below_upper=float(hi-F(f)),independent_checks=checks)
    save(OUT/'comparison.json',report)
    assert max(a,lo)<=min(b,hi),'Conflicting certificates'
    table['coefficient_intervals'][7][1]=cert['coefficient_interval']
    table['whole_domain'].append([8,3])
    traces,_=trace_inputs()
    all_checks=weighted_checks(traces,table)
    save(OUT/'weighted_traces.json',all_checks)
    table.update(previous_table_before_prime3=str(previous),previous_table_before_prime3_hash=digest(previous),
        eighth_full_prime3_hash=digest(cert_path),prime3_comparison_hash=digest(OUT/'comparison.json'),
        weighted_trace_data_hash=digest(OUT/'weighted_traces.json'))
    save(OUT/'eight_state_summary.json',table)
    print(report['strict_containment'],report['improvement'],f,report['fourier_inside'],flush=True)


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
