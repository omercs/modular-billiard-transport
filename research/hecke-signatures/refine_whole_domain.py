"""Sharpen the saved full-domain expectation using the exact mixture inequality.

Q=(1-t)*a + t*b, 0<=t<=s^2, |b|<=M. For |Q|<=M and s^2<1,
(Q-M*s^2)/(1-s^2) <= a <= (Q+M*s^2)/(1-s^2).
No eigenvalue/prime reference data are read.
"""
import hashlib,json
from fractions import Fraction
from pathlib import Path
from certify_quasimode import arb,ctx,qpair
from certify_isolation import dyadic,rounded_interval


def fraction(pair):return Fraction(int(pair[0]),int(pair[1]))


def refine(directory):
    path=Path(directory)/'certificate.json';base=json.loads(path.read_text());ctx.prec=768
    t=arb(qpair(base['projection_squared_bound_exact']));M=3/arb(2).sqrt()
    ql=arb(qpair(base['expectation_lower_exact']));qh=arb(qpair(base['expectation_upper_exact']))
    assert 0<=t<1 and ql>=-M and qh<=M
    lower=(ql-M*t)/(1-t);upper=(qh+M*t)/(1-t)
    result=dict(status='sharper coefficient enclosure from the validated full-domain expectation',
       formula='(Q-M*s^2)/(1-s^2) <= a_2 <= (Q+M*s^2)/(1-s^2)',
       source=str(path),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
       verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       coefficient_interval=rounded_interval(lower,upper,15),
       coefficient_lower_exact=dyadic(lower.lower()),coefficient_upper_exact=dyadic(upper.upper()),
       earlier_symmetric_interval=base['coefficient_interval'],precision_bits=768,
       scope='Same isolated first odd state, trial, integral, projection estimate and trust assumptions.')
    lo,hi=map(Fraction,result['coefficient_interval']);oldlo,oldhi=map(Fraction,base['coefficient_interval'])
    assert oldlo<lo<hi<oldhi
    assert lo<=fraction(result['coefficient_lower_exact']) and hi>=fraction(result['coefficient_upper_exact'])
    # Independently reconstruct the radius and midpoint of the algebraic interval.
    center=(ql+qh)/(2*(1-t));radius=(qh-ql+2*M*t)/(2*(1-t))
    assert (center-radius).overlaps(lower) and (center+radius).overlaps(upper)
    result['width_exact']=str(hi-lo)
    local=json.loads(Path('results_inversion/prime_2.json').read_text())
    a,b=map(Fraction,local['coefficient_interval']);result['width_improvement_over_local']=float((b-a)/(hi-lo))
    (Path(directory)/'spectral_refinement.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    results=[refine(p) for p in ['results_whole_domain','results_whole_domain_reverse']]
    assert results[0]['coefficient_interval']==results[1]['coefficient_interval']
    print(json.dumps({k:results[0][k] for k in ['coefficient_interval','width_exact','width_improvement_over_local']},indent=2))
