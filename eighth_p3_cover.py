"""Exact prime-3 charts for a trial supported up to height seven."""
from copy import deepcopy
from fractions import Fraction as F
from itertools import combinations

from certify_quasimode import fmpq_mpoly_ctx
from check_odd_prime import audit_interfaces, boundary, edges
from odd_prime_cover import at, build, canonical, curve, difference, minimum


def charts():
    patches = build(3)
    for index, patch in enumerate(patches):
        old = F(25,9) if patch['term']=='up' else F(25)
        new = F(49,9) if patch['term']=='up' else F(49)
        if edges(patch)[1] == curve(1,0,old):
            patch['high'] = ['1','0',str(new)]
        patch['name'] = f"p3_{index:02d}"
    return patches


def check_cover(patches):
    terms = ['up',0,1,2]
    if set(p['term'] for p in patches)!=set(terms):
        raise ValueError('Incomplete set of Hecke summands')
    slabs = []
    for term in terms:
        cells = [p for p in patches if p['term']==term]
        cap = curve(1,0,F(49,9) if term=='up' else 49)
        for p in cells:
            a,b,c,d = p['matrix']
            if not all(isinstance(v,int) for v in (a,b,c,d)) or a*d-b*c!=3 or p['sign'] not in (-1,1):
                raise ValueError('Invalid determinant or reflection')
            if term=='up':
                if a%3 or c!=0 or abs(d)!=1:
                    raise ValueError('Invalid upward matrix or target height')
            elif (b-a*term)%3 or (d-c*term)%3 or (c==0 and abs(d)!=3):
                raise ValueError('Invalid downward coset or target height')
            l,r=map(F,p['x'])
            lo,hi=edges(p)
            if not 0<=l<r<=F(1,2) or lo==hi:
                raise ValueError('Invalid patch range')
            tests=[difference(hi,lo),difference(lo,curve(k=1)),difference(cap,hi)]
            for v,w,k in canonical(p['matrix'],p['sign']):
                for h,m,b0 in (lo,hi):
                    tests.append((v*h,v*m+w,v*b0+k))
            if any(minimum(poly,l,r)<0 for poly in tests):
                raise ValueError('Noncanonical image, wrong reflection or source cutoff')
        cuts=sorted({F(0),F(1,2)} | {F(s) for p in cells for s in p['x']})
        for l,r in zip(cuts,cuts[1:]):
            x=(l+r)/2
            active=sorted((p for p in cells if F(p['x'][0])<x<F(p['x'][1])),
                          key=lambda p:at(edges(p)[0],x))
            previous=curve(k=1)
            for p in active:
                lo,hi=edges(p)
                if lo!=previous:
                    raise ValueError('Gap or interior overlap')
                previous=hi
            if previous!=cap:
                raise ValueError('Incomplete vertical support')
            slabs.append(dict(term=term,x=[str(l),str(r)],chain=[p['name'] for p in active]))
    return slabs


def audit():
    patches=charts()
    slabs=check_cover(patches)
    seams=audit_interfaces(patches)
    vertices=[]
    for term in ('up',0,1,2):
        cells=[p for p in patches if p['term']==term]
        for x in sorted({F(s) for p in cells for s in p['x']}):
            active=[p for p in cells if F(p['x'][0])<=x<=F(p['x'][1])]
            for q in sorted({at(edge,x) for p in active for edge in edges(p)}):
                meeting=[p for p in active if at(edges(p)[0],x)<=q<=at(edges(p)[1],x)]
                assert meeting
                for a,b in combinations(meeting,2):
                    (wa,za),(wb,zb)=boundary(a,x,q),boundary(b,x,q)
                    assert wa==wb or (za and zb)
                vertices.append(dict(term=term,x=str(x),q=str(q),cells=[p['name'] for p in meeting]))
    pc=fmpq_mpoly_ctx.get(('x','y'),'lex')
    x,y=pc.gens()
    cutoffs=[]
    for p in patches:
        a,b,c,d=p['matrix']
        D=(c*x+d)**2+c*c*y*y
        U=(a*x+b)*(c*x+d)+a*c*y*y
        V=(a*d-b*c)*y
        def deriv(poly,i):
            return poly.derivative(i)*D-poly*D.derivative(i)
        assert deriv(U,0)*deriv(V,1)-deriv(U,1)*deriv(V,0)==9*D**2 and V==3*y
        if c==0:
            factor=F(3,d*d)
            if p['term']=='up':
                assert factor==3 and edges(p)[1]==curve(1,0,F(49,9))
                rule="Y'=3y, support through y=7/3"
            else:
                assert factor==F(1,3)
                rule="Y'=y/3 <= 7/3"
        else:
            assert c*c>=1 and F(12,c**4)<49
            rule="Y' <= 3/(c^2 y) <= 2 sqrt(3)/c^2 < 7"
        cutoffs.append(dict(name=p['name'],rule=rule))
    rejected=[]
    def reject(name,bad):
        try:
            check_cover(bad)
        except ValueError:
            rejected.append(name)
        else:
            raise AssertionError('Invalid cover accepted: '+name)
    for i,p in enumerate(patches):
        reject('omit '+p['name'],patches[:i]+patches[i+1:])
        reject('duplicate '+p['name'],patches+[p])
        bad=deepcopy(patches)
        bad[i]['sign']*=-1
        reject('wrong sign '+p['name'],bad)
        top=F(49,9) if p['term']=='up' else 49
        if edges(p)[1]==curve(1,0,top):
            bad=deepcopy(patches)
            bad[i]['high']=['1','0',str(F(25,9) if p['term']=='up' else 25)]
            reject('height-5 cutoff '+p['name'],bad)
    bad=deepcopy(patches)
    bad[-1]['term']=1
    reject('wrong downward coset',bad)
    bad=deepcopy(patches)
    bad[0]['high']=['1','0','49']
    reject('untruncated upward image',bad)
    assert len(patches)==19 and seams==18
    return dict(patches=patches,slabs=slabs,common_segments=seams,vertices=vertices,
                image_cutoffs=cutoffs,symbolic_jacobians=len(patches),rejected_controls=rejected)
