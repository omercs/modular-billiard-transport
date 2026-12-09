"""Exact full-support branch certificates for the odd primes 3 and 5.

A curve (h,m,k) represents q=h*x**2+m*x+k, where q=x**2+y**2.
A half-plane (v,w,k) represents v*q+w*x+k >= 0.
"""
from fractions import Fraction as F
from itertools import product
from math import floor


def curve(h=0,m=0,k=0):
    return tuple(map(F,(h,m,k)))


def at(poly,x):
    h,m,k=poly
    return (h*x+m)*x+k


def difference(a,b):
    return tuple(x-y for x,y in zip(a,b))


def minimum(poly,left,right):
    h,m,_=poly
    values=[at(poly,left),at(poly,right)]
    if h>0 and left < -m/(2*h) < right:
        values.append(at(poly,-m/(2*h)))
    return min(values)


def canonical(matrix,sign):
    a,b,c,d=matrix
    U=(a*c,a*d+b*c,b*d)
    V=(c*c,2*c*d,d*d)
    W=(a*a,2*a*b,b*b)
    return [tuple(sign*u for u in U),tuple(v-2*sign*u for v,u in zip(V,U)),
            difference(W,V)]


def slab(term,M,sign,left,right,low,high):
    return dict(term=term,matrix=list(M),sign=sign,x=list(map(str,(left,right))),
                low=list(map(str,low)),high=list(map(str,high)))


def core_slabs(p,term,M,sign):
    # Intersect the three canonical half-planes and the source rectangle.
    inequalities=canonical(M,sign)+[(1,0,-1),(-1,0,p*p)]
    lower=set()
    upper=set()
    for v,w,k in inequalities:
        if v:
            (lower if v>0 else upper).add(curve(0,F(-w,v),F(-k,v)))
    for low,high in product(sorted(lower),sorted(upper)):
        if low==high:
            continue
        left,right=F(0),F(1,2)
        # An affine function of q takes its extrema at one of the two edges.
        for v,w,k in inequalities:
            for _,m,b in (low,high):
                slope=v*m+w
                offset=v*b+k
                if slope>0:
                    left=max(left,-offset/slope)
                elif slope<0:
                    right=min(right,-offset/slope)
                elif offset<0:
                    right=left
        if left<right and at(low,(left+right)/2)<at(high,(left+right)/2):
            yield slab(term,M,sign,left,right,low,high)


def build(p):
    if p not in (3,5):
        raise ValueError('Proved cutoff argument covers p=3 and p=5.')
    patches=[]
    for j in range(p):
        shift=(j+1)//2
        patches.append(slab('up',(p,-shift,0,1),(-1)**j,F(j,2*p),F(j+1,2*p),
                            curve(k=1),curve(1,0,F(25,p*p))))
    for term in range(p):
        # Finite discovery search. The coverage proof below independently
        # determines sufficiency of this list, without assuming a word bound.
        for a,c,d in product(range(-6,7),range(0,4),range(-8,9)):
            if c==0:
                if a!=1 or d!=p:
                    continue
                bs=[term-p,term]
            else:
                if (a*d-p)%c:
                    continue
                bs=[(a*d-p)//c]
            for b in bs:
                if (b-a*term)%p or (d-c*term)%p:
                    continue
                M=(a,b,c,d)
                for sign in (-1,1):
                    patches.extend(core_slabs(p,term,M,sign))
        b=term if 2*term<p else term-p
        patches.append(slab(term,(1,b,0,p),1 if b>=0 else -1,F(0),F(1,2),
                            curve(k=p*p),curve(1,0,25)))
    check(p,patches)
    return patches


def check(p,patches):
    if p not in (3,5):
        raise ValueError('Unsupported prime')
    terms=['up',*range(p)]
    if set(t['term'] for t in patches)!=set(terms):
        raise ValueError('Wrong summands')
    for t in patches:
        a,b,c,d=t['matrix']
        sign=t['sign']
        term=t['term']
        if a*d-b*c!=p or sign not in (-1,1):
            raise ValueError('Determinant or sign')
        # M*initial^{-1} must belong to SL(2,Z); determinant is already one.
        if term=='up':
            if a%p or c%p or c!=0 or abs(d)!=1:
                raise ValueError('Wrong upward coset or height')
        elif (b-a*term)%p or (d-c*term)%p:
            raise ValueError('Wrong downward coset')
        l,r=map(F,t['x'])
        L,H=(tuple(map(F,t[k])) for k in ('low','high'))
        if not 0<=l<r<=F(1,2) or minimum(difference(H,L),l,r)<0 or L==H:
            raise ValueError('Invalid vertical patch')
        if minimum(difference(L,curve(k=1)),l,r)<0:
            raise ValueError('Below source arc')
        for v,w,k in canonical(t['matrix'],sign):
            for h,m,b0 in (L,H):
                if minimum((v*h,v*m+w,v*b0+k),l,r)<0:
                    raise ValueError('Invalid canonical image or reflection')
    chains=[]
    for term in terms:
        cells=[t for t in patches if t['term']==term]
        edges=sorted({F(0),F(1,2)}|{F(e) for t in cells for e in t['x']})
        for l,r in zip(edges,edges[1:]):
            x=(l+r)/2
            active=[t for t in cells if F(t['x'][0])<x<F(t['x'][1])]
            active.sort(key=lambda t:at(tuple(map(F,t['low'])),x))
            last=curve(k=1)
            for t in active:
                if tuple(map(F,t['low']))!=last:
                    raise ValueError('Gap, overlap, or duplicate')
                last=tuple(map(F,t['high']))
            if last!=curve(1,0,F(25,p*p) if term=='up' else 25):
                raise ValueError('Missing upper region')
            chains.append(dict(term=term,x=[str(l),str(r)],pieces=len(active)))
    return chains


if __name__=='__main__':
    import json
    from pathlib import Path
    for p in (3,5):
        patches=build(p)
        out=Path(f'results_odd_prime/p{p}')
        out.mkdir(parents=True,exist_ok=True)
        (out/'coverage.json').write_text(json.dumps(dict(prime=p,patches=patches,
                coverage=check(p,patches)),indent=2)+'\n')
        print(p,len(patches),[sum(t['term']==term for t in patches) for term in ['up',*range(p)]])
