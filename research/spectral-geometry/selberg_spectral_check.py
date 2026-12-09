"""Bound the spectral side of odd level-one heat and Hecke traces."""
import json
from fractions import Fraction as F
from pathlib import Path
from certify_quasimode import arb,ctx,qtext
from certify_isolation import dyadic
from certify_odd_prime import save


def data(path):
    return json.loads(Path(path).read_text())


def ball(pair):
    a,b=(arb(qtext(s)) for s in pair)
    return a.union(b)


def record(b):
    return dict(display=b.str(12),lower=dyadic(b.lower()),upper=dyadic(b.upper()))


def main():
    ctx.prec=384
    isolated=data('results_second_state/recurrence.json')
    spectrum=[isolated['first_interval'],isolated['second_interval']]
    further=data('results_certification/certified_intervals.json')[2:]
    coeffs={r['prime']:[r['interval'],data(f"results_second_state/local_prime_{r['prime']}.json")['interval']]
            for r in data('results_odd_prime/first_state_signature.json')}
    s0=arb(qtext('1/20'))
    k=arb.pi()**2
    K=((-(arb(1)/4+3*k)*s0).exp()/
       ((1-(-9*k*s0).exp())*(1-(-6*k*s0).exp())*(1-(-k*s0).exp())))
    B=arb(qtext(isolated['third_lower_display']))
    rows=[]
    for time in ('0.1','0.25','0.5'):
        tau=arb(qtext(time))
        weights=[(-tau*ball(e)).exp() for e in spectrum]
        known=sum(weights)
        tail=(K*(-(tau-s0)*B).exp()).upper()
        lower=(known+sum((-tau*ball(item['lambda_interval'])).exp() for item in further)).lower()
        upper=(known+tail).upper()
        assert lower>0 and lower<upper
        row=dict(time=time,unweighted=record(lower.union(upper)),
                 absolute_tail_past_second=dyadic(tail),weighted={})
        for p,intervals in coeffs.items():
            center=sum(w*ball(iv) for w,iv in zip(weights,intervals))
            radius=(p+1)/arb(p).sqrt()*tail
            row['weighted'][str(p)]=record((center-radius).lower().union((center+radius).upper()))
        rows.append(row)
    # Published R values truncated to 15 decimals, bracketed generously by one
    # unit in the last place. Compare externally ONLY after freezing trace targets.
    published=[('1.2','odd','12.173008324679677'),('1.3','even','13.779751351890738'),
               ('1.4','odd','14.358509518259812')]
    compare=[]
    for label,parity,r in published:
        low=F(r)-F(1,10**15)
        high=F(r)+F(1,10**15)
        interval=(F(1,4)+low**2,F(1,4)+high**2)
        matches=[j+1 for j,(a,b) in enumerate([*spectrum,*[e['lambda_interval'] for e in further]])
                 if F(a)<=interval[0] and interval[1]<=F(b)]
        compare.append(dict(label=label,parity=parity,r_prefix=r,matching_local_enclosures=matches))
    assert [v['matching_local_enclosures'] for v in compare]==[[2],[],[3]]
    save(Path('results_odd_prime/selberg_spectral_targets.json'),dict(
         scope='Spectral-side intervals only. Independent geometric trace evaluation pending.',
         comparison_time='1/20',strip_trace_upper=dyadic(K.upper()),rows=rows,
         posthoc_LMFDB_parity_check=compare))
    for row in rows:
        print(row['time'],row['unweighted']['display'],row['weighted']['2']['display'])


if __name__=='__main__':
    main()
