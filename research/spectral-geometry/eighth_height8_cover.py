"""Construct and independently check the six Hecke sheets at prime 5 and Y=8."""
from copy import deepcopy
from fractions import Fraction as F
from itertools import combinations

from certify_quasimode import fmpq_mpoly_ctx
from check_odd_prime import audit_interfaces, boundary, edges
from odd_prime_cover import at, build, canonical, curve, difference, minimum

TERMS = ('up', 0, 1, 2, 3, 4)


def top(term):
    return curve(1, 0, F(64, 25) if term == 'up' else 64)


def charts():
    patches = build(5)
    for i, patch in enumerate(patches):
        term = patch['term']
        old_cap = curve(1, 0, 1 if term == 'up' else 25)
        if edges(patch)[1] == old_cap:
            patch['high'] = list(map(str, top(term)))
        patch['name'] = f'p5_{i:02d}'
    return patches


def partition(patches):
    if {p['term'] for p in patches} != set(TERMS):
        raise ValueError('Missing or extra Hecke representative')
    slabs = []
    for term in TERMS:
        cells = [p for p in patches if p['term'] == term]
        for p in cells:
            a,b,c,d = p['matrix']
            if not all(type(v) is int for v in (a,b,c,d)) or a*d-b*c != 5 or p['sign'] not in (-1,1):
                raise ValueError('Invalid matrix or sign')
            if term == 'up':
                if a%5 or c!=0 or abs(d)!=1:
                    raise ValueError('Incorrect upward coset or height')
            elif (b-a*term)%5 or (d-c*term)%5 or (c==0 and abs(d)!=5):
                raise ValueError('Incorrect downward coset or height')
            l,r = map(F,p['x'])
            lo,hi = edges(p)
            if not 0 <= l < r <= F(1,2) or lo == hi:
                raise ValueError('Invalid patch range')
            tests = [difference(hi,lo),difference(lo,curve(k=1)),difference(top(term),hi)]
            for v,w,k in canonical(p['matrix'],p['sign']):
                tests.extend((v*h,v*m+w,v*n+k) for h,m,n in (lo,hi))
            if any(minimum(poly,l,r)<0 for poly in tests):
                raise ValueError('Failed closed source, sign, or target inequality')
        cuts = sorted({F(0),F(1,2)} | {F(s) for p in cells for s in p['x']})
        for l,r in zip(cuts,cuts[1:]):
            x = (l+r)/2
            active = sorted((p for p in cells if F(p['x'][0])<x<F(p['x'][1])),
                            key=lambda p:at(edges(p)[0],x))
            previous = curve(k=1)
            for p in active:
                lo,hi = edges(p)
                if previous != lo:
                    raise ValueError('Gap, duplicate or interior overlap')
                previous = hi
            if previous != top(term):
                raise ValueError('Missing height-8 support')
            slabs.append(dict(term=term,x=[str(l),str(r)],cells=[p['name'] for p in active]))
    return slabs


from eighth_p5_cover import boundaries


def audit():
    patches = charts()
    slabs = partition(patches)
    seams,vertices = boundaries(patches,slabs)
    pc = fmpq_mpoly_ctx.get(('x','y'),'lex')
    x,y = pc.gens()
    cutoffs = []
    for p in patches:
        a,b,c,d=p['matrix']
        D=(c*x+d)**2+c*c*y*y
        U=(a*x+b)*(c*x+d)+a*c*y*y
        V=(a*d-b*c)*y
        def numerator(poly,i):
            return poly.derivative(i)*D-poly*D.derivative(i)
        assert numerator(U,0)*numerator(V,1)-numerator(U,1)*numerator(V,0)==25*D**2 and V==5*y
        if p['term']=='up':
            assert c==0 and d*d==1 and edges(p)[1]==top('up')
            rule='5y reaches 8 exactly at y=8/5'
        elif c==0:
            assert d*d==25
            rule='y/5 <= 8/5'
        else:
            assert F(100,3*c**4)<64
            rule=f"Y' <= 5/({c*c}y) <= 10/({c*c} sqrt(3)) < 8"
        cutoffs.append(dict(patch=p['name'],rule=rule))
    # Apply the inverse of each upward fold to the complete direct downward region.
    pairs=[]
    for p in (row for row in patches if row['term']=='up'):
        _,b,_,d=p['matrix']
        k,s=-b,p['sign']
        assert d==1
        direct=[v for v in patches if v['term']==(s*k)%5 and v['matrix']==[1,s*k,0,5]]
        direct.sort(key=lambda v:at(edges(v)[0],F(1,4)))
        expected=curve(0,-2*k*s,25-k*k)
        for v in direct:
            assert v['x']==['0','1/2'] and v['sign']==s and edges(v)[0]==expected
            expected=edges(v)[1]
        assert direct and expected==top((s*k)%5)
        pairs.append(dict(up=p['name'],direct=[v['name'] for v in direct]))
    rejected=[]
    def reject(label,bad):
        try:
            partition(bad)
        except ValueError:
            rejected.append(label)
        else:
            raise AssertionError('Accepted invalid cover: '+label)
    for i,p in enumerate(patches):
        reject('omit '+p['name'],patches[:i]+patches[i+1:])
        reject('duplicate '+p['name'],patches+[p])
        bad=deepcopy(patches)
        bad[i]['sign']*=-1
        reject('flip '+p['name'],bad)
        if edges(p)[1]==top(p['term']):
            bad=deepcopy(patches)
            bad[i]['high']=['1','0','49/25' if p['term']=='up' else '49']
            reject('old cutoff '+p['name'],bad)
    bad=deepcopy(patches)
    bad[-1]['term']=2
    reject('wrong coset',bad)
    bad=deepcopy(patches)
    bad[0]['high']=['1','0','64']
    reject('unhandled upward cutoff',bad)
    assert [sum(p['term']==t for p in patches) for t in TERMS]==[5,10,7,7,7,7]
    assert len(seams)==47 and len(pairs)==5
    return dict(patches=patches,slabs=slabs,seams=seams,vertices=vertices,cutoffs=cutoffs,
                reciprocal_pairs=pairs,jacobians=len(patches),controls=rejected)
