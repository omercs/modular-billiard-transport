"""Independent grids, rational endpoint checks, and complete boundary audits."""
import copy
import json
from fractions import Fraction as F
from math import isqrt
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import legval2d
from scipy.special import roots_legendre
from certify_quasimode import outward_decimal
from certify_odd_prime import CANDIDATE, digest, save
from maass_experiment import pullback
from odd_prime_cover import at, build, check


def read(path):
    return json.loads(Path(path).read_text())


def rational(pair):
    return F(*map(int,pair))


def edges(patch):
    return [tuple(map(F,patch[k])) for k in ('low','high')]


def boundary(patch,x,q):
    # Canonical point in rational coordinates (|X|,Y/y). Same y on both sides.
    a,b,c,d=patch['matrix']
    D=c*c*q+2*c*d*x+d*d
    U=a*c*q+(a*d+b*c)*x+b*d
    W=a*a*q+2*a*b*x+b*b
    return ((patch['sign']*U/D,F(a*d-b*c)/D,patch['sign']),
            U==0 or 2*abs(U)==D or W==D)


def check_boundary_pair(a,b,points):
    # In a chart edge q is quadratic in x, or x constant and q linear.
    # Cross-products for equal coordinates have degree <=4, wall factors
    # degree <=2. Check each identity as a whole; five exact nodes suffice.
    pairs=[(boundary(a,x,q),boundary(b,x,q)) for x,q in points]
    assert all(t[0]==u[0] for t,u in pairs) or (
        all(t[1] and u[1] for t,u in pairs) and len(points)>=9)
    # For the wall alternative: product U*(2U-D)*(2U+D)*(W-D)
    # has degree <=8. Nine distinct zeros imply identically zero on the edge.


def audit_interfaces(patches):
    count=0
    for term in dict.fromkeys(t['term'] for t in patches):
        cells=[t for t in patches if t['term']==term]
        cuts=sorted({F(s) for t in cells for s in t['x']})
        for l,r in zip(cuts,cuts[1:]):
            x=(l+r)/2
            active=sorted((t for t in cells if F(t['x'][0])<x<F(t['x'][1])),
                          key=lambda t:at(edges(t)[0],x))
            for a,b in zip(active,active[1:]):
                upper=edges(a)[1]
                assert upper==edges(b)[0]
                nodes=[l+(r-l)*j/10 for j in range(1,10)]
                check_boundary_pair(a,b,[(s,at(upper,s)) for s in nodes])
                count+=1
        for x in cuts[1:-1]:
            left=[t for t in cells if F(t['x'][0])<x<=F(t['x'][1])]
            right=[t for t in cells if F(t['x'][0])<=x<F(t['x'][1])]
            for a in left:
                for b in right:
                    if a==b:
                        continue
                    lo=max(at(edges(t)[0],x) for t in (a,b))
                    hi=min(at(edges(t)[1],x) for t in (a,b))
                    if lo<hi:
                        check_boundary_pair(a,b,[(x,lo+(hi-lo)*j/10) for j in range(1,10)])
                        count+=1
    return count


def controls(p,patches):
    def reject(cells):
        try:
            check(p,cells)
        except ValueError:
            return
        raise AssertionError('Invalid cover accepted')
    for i in range(len(patches)):
        reject(patches[:i]+patches[i+1:])
    reject(patches+[patches[-1]])
    for key,value in [('sign',-patches[-1]['sign']),('term',0),('high',['1','0','26'])]:
        bad=copy.deepcopy(patches)
        bad[-1][key]=value
        reject(bad)
    return len(patches)+4


def coordinates(t,x,zeta):
    # Uses NumPy on reals. zeta between 0 and 1.
    low,high=[np.sqrt((float(h)-1)*x*x+float(m)*x+float(k)) for h,m,k in edges(t)]
    return low+zeta*(high-low),high-low


def grids(p,patches,records,out):
    source=read(CANDIDATE)
    co=np.array(source['states'][0]['coefficients']).reshape(source['nx'],source['ny'])
    assert all(F(float(a))==rational(b) for a,b in zip(co.ravel(),source['states'][0]['coefficient_rationals']))
    def trial(z):
        x,y=z.real,z.imag
        return np.where(y<=5,x*(.5-x)*(x*x+y*y-1)*(5-y)**2*
                        legval2d(4*x-1,(2*y-5.75)/4.25,co),0.)
    def reduced(t,z):
        w=p*z if t['term']=='up' else (z+t['term'])/p
        return pullback(w.ravel()).reshape(z.shape)
    rng=np.random.default_rng(2026120100+p)
    pts={}
    max_map=0.
    for i,t in enumerate(patches):
        l,r=map(lambda s:float(F(s)),t['x'])
        x=rng.uniform(l,r,256)
        y,_=coordinates(t,x,rng.random(256))
        z=x+1j*y
        a,b,c,d=t['matrix']
        fixed=(a*z+b)/(c*z+d)
        red=reduced(t,z)
        max_map=max(max_map,float(np.max(abs(fixed-red))))
        assert np.all(np.sign(red.real)==t['sign'])
        pts[str(i)]=z
    assert max_map<2e-12
    np.savez(out/'holdouts.npz',**pts)
    rows=[]
    for nx,ny in [(41,65),(73,109)]:
        xs,wx=roots_legendre(nx)
        ys,wy=roots_legendre(ny)
        values=[]
        for t in patches:
            l,r=map(lambda s:float(F(s)),t['x'])
            x=l+(xs[:,None]+1)*(r-l)/2
            y,jac=coordinates(t,x,(ys[None,:]+1)/2)
            z=x+1j*y
            red=reduced(t,z)
            image=np.sign(red.real)*trial(abs(red.real)+1j*red.imag)
            val=np.sum((wx[:,None]*wy[None,:])*((r-l)/4)*jac/y**2*trial(z)*image)
            values.append(float(val))
        x=(xs[:,None]+1)/4
        g=np.sqrt(1-x*x)
        y=g+(ys[None,:]+1)*(5-g)/2
        mass=np.sum(wx[:,None]*wy[None,:]*(5-g)/8*trial(x+1j*y)**2/y**2)
        err=max(abs(val-float((rational(t['lower'])+rational(t['upper']))/2)) for val,t in zip(values,records))
        assert err<2e-11 and abs(mass-1)<2e-11
        rows.append(dict(orders=[nx,ny],integrals=values,max_patch_error=err,
                         mass=float(mass),expectation=float(sum(values)/np.sqrt(p)/mass)))
    return dict(points=len(patches)*256,seed=2026120100+p,max_coordinate_error=max_map,grids=rows)


def recombine(p):
    t=max(rational(read(f'results_second_state/{m}.json')['first_projection_squared_upper'])
          for m in ('recurrence','hypergeometric'))
    if p==2:
        runs=[read(f'{s}/certificate.json') for s in ['results_whole_domain','results_whole_domain_reverse']]
        intervals=[tuple(rational(r[f'expectation_{e}_exact']) for e in ('lower','upper')) for r in runs]
        assert all(r['candidate_sha256']==digest(CANDIDATE) for r in runs)
    else:
        out=Path(f'results_odd_prime/p{p}')
        patches=build(p)
        assert read(out/'coverage.json')['patches']==patches
        records=[]
        intervals=[]
        for order in ('x','t'):
            folder=out/order
            cert=read(folder/'certificate.json')
            config=read(folder/'config.json')
            assert config['candidate_hash']==digest(CANDIDATE) and config['patches']==patches
            assert cert['config_hash']==digest(folder/'config.json')
            assert all(digest(s)==h for s,h in config['sources'].items())
            integrals=[folder/f'patch_{i:02}.json' for i in range(len(patches))]
            assert list(map(digest,integrals))==cert['patch_hashes']
            records.append(list(map(read,integrals)))
            intervals.append(tuple(map(rational,cert['expectation'])))
        for a,b in zip(*records):
            assert max(rational(t['lower']) for t in (a,b))<=min(rational(t['upper']) for t in (a,b))
        validation=grids(p,patches,records[0],out)
        validation.update(checked_interface_segments=audit_interfaces(patches),rejected_covers=controls(p,patches))
        save(out/'validation.json',validation)
    assert max(i[0] for i in intervals)<=min(i[1] for i in intervals)
    # Conservatively use the hull of both full enclosures for reporting.
    ql=min(i[0] for i in intervals)
    qh=max(i[1] for i in intervals)
    scale=10**23
    M=F(isqrt((p+1)**2*scale**2//p)+1,scale)
    assert M*M*p>=(p+1)**2 and -M<ql<=qh<M and 0<=t<1
    lo=(ql-M*t)/(1-t)
    hi=(qh+M*t)/(1-t)
    decimal=[outward_decimal(lo,15),outward_decimal(hi,15,True)]
    old=read('results/operator_prime_signatures.json')['states'][0]['primes']
    ref=next(a['coefficient'] for a in old if a['prime']==p)
    return dict(prime=p,interval=decimal,expectation_exact=list(map(str,(ql,qh))),
                projection_squared_upper=str(t),norm_upper=str(M),width=str(F(decimal[1])-F(decimal[0])),
                old_floating_estimate=ref,old_estimate_inside=lo<=F(ref)<=hi,
                old_distance_to_enclosure=float(max(F(0),lo-F(ref),F(ref)-hi)))


if __name__=='__main__':
    result=[recombine(p) for p in (2,3,5)]
    save(Path('results_odd_prime/first_state_signature.json'),result)
    for row in result:
        print(row['prime'],row['interval'],row['old_estimate_inside'],row['old_distance_to_enclosure'])
