"""Audit the frozen target, and turn positive heat budgets into finite counts."""
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path

from certify_quasimode import arb,ctx,qpair,qtext,outward_decimal,fraction_of_exact_arb
from certify_isolation import dyadic
from certify_odd_prime import save
from flint import dirichlet_char
from selberg_geometric_trace import primitive_L,character,discriminant_parts

ROOT=Path('results_selberg_geometry')
FROZEN=Path('results_odd_prime/selberg_spectral_targets.json')


def read(path):
    return json.loads(Path(path).read_text())


def ends(record):
    return tuple(F(*map(int,record[k])) for k in ('lower','upper'))


def runs(d,m):
    prefix=ROOT if d==4 else ROOT/f'window_1_{d}'
    ts=(96,120) if d==4 else (40,48)
    return [read(prefix/f'b{b}_t{t}_u{u}/index_{m}.json')
            for b,t,u in zip((192,256),ts,(12,16))]


def hull(d,m):
    pair=[ends(r['odd_trace']) for r in runs(d,m)]
    assert max(r[0] for r in pair)<=min(r[1] for r in pair)
    return min(r[0] for r in pair),max(r[1] for r in pair)


def L_checks():
    tested=[]
    ds={discriminant_parts(r['D'])[0] for m in [1,2,3,5] for r in runs(4,m)[0]['discriminants']}
    for d in sorted(ds):
        if abs(d)>100:
            continue
        N=abs(d)
        for label in range(1,N):
            if math.gcd(label,N)!=1:
                continue
            ch=dirichlet_char(N,label)
            if not ch.is_real() or not ch.is_primitive() or ch.parity()!=int(d<0):
                continue
            if all(ch(a).real.contains(character(d,a)) and ch(a).imag.contains(0) for a in range(1,N+1)):
                v=ch.l(1)
                assert v.real.overlaps(primitive_L(d)) and v.imag.contains(0)
                tested.append(d)
                break
        else:
            raise ValueError(f'No Conrey character for {d}')
    return tested


def main():
    ctx.prec=384
    expected=next(r for r in read(FROZEN)['rows'] if r['time']=='0.25')
    comparisons=[]
    for d in (4,16,20):
        for m in (1,2,3,5):
            l,h=hull(d,m)
            if d!=4:
                continue
            target=expected['unweighted'] if m==1 else expected['weighted'][str(m)]
            a,b=ends(target)
            assert a<l<=h<b and h-l<F('2e-14')
            assert 2*h<a or 2*l>b  # deliberately omit odd projection factor 1/2
            comparisons.append(dict(index=m,whole_geometry_interval_inside_frozen_target=True,
                                    projection_factor_control_rejected=True,width=float(h-l)))
    initial=read('results_second_state/recurrence.json')
    levels=[initial['first_interval'],initial['second_interval']]
    levels.extend(r['lambda_interval'] for r in read('results_certification/certified_intervals.json')[2:])
    assert all(F(a[1])<F(b[0]) for a,b in zip(levels,levels[1:]))
    counts=[]
    tails={}
    for d in (4,16,20):
        l,h=hull(d,1)
        lo=arb(qtext(str(l)))
        hi=arb(qtext(str(h)))
        for i,(start,end) in enumerate(levels,1):
            lo-=(-arb(qtext(start))/d).exp()
            hi-=(-arb(qtext(end))/d).exp()
            assert hi>0
            bound=-d*hi.log()
            threshold=outward_decimal(fraction_of_exact_arb(bound.lower()),2)
            assert hi<(-arb(qtext(threshold))/d).exp()
            counts.append(dict(denominator=d,selected=i,other_level_strict_lower=threshold,
                               remaining_upper=dyadic(hi.upper()),remaining_lower=dyadic(lo.lower())))
        tails[d]=(lo,hi)
    thresholds=[r['other_level_strict_lower'] for r in counts if r['denominator']==16 and r['selected']==6]
    assert len(thresholds)==1 and F(thresholds[0])>F(levels[-1][1])
    assert tails[16][0]>0 and tails[20][0]>0
    # Remaining heat traces share exactly the same omitted states.
    ratio=tails[16][0]/tails[20][1]
    upper=(-ratio.log()/(arb(1)/16-arb(1)/20)).upper()
    cap=outward_decimal(fraction_of_exact_arb(upper),2,True)
    assert ratio>(-(arb(1)/16-arb(1)/20)*arb(qtext(cap))).exp()
    output=dict(frozen_target_sha256=hashlib.sha256(FROZEN.read_bytes()).hexdigest(),
                geometric_verifier_sha256=hashlib.sha256(Path('selberg_geometric_trace.py').read_bytes()).hexdigest(),
                L_function_crosschecks=L_checks(),comparisons=comparisons,heat_budgets=counts,
                six_ordered_simple_intervals=levels,exact_count=6,
                strict_seventh_interval=[thresholds[0],cap],
                seventh_multiplicity='undetermined by this bound')
    save(ROOT/'count_and_validation.json',output)
    print('Number of isolated consecutive odd levels:',len(levels))
    print('Seventh eigenvalue strictly between',thresholds[0],'and',cap)
    print('Independent primitive-L checks:',len(output['L_function_crosschecks']))


if __name__=='__main__':
    main()
