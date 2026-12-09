"""Locate squared centered residual of the one frozen trial by source height."""
from fractions import Fraction as F

from certify_odd_prime import digest, save
from certify_quasimode import Moments, arb, ctx, polynomial, qtext
from check_eighth_precision_trial import DECISION, WITNESS
from check_odd_prime import read
from eighth_precision_trial import FIT, OUT
from eighth_richer_trial import METHODS, endpoints


def as_ball(pair):
    lo,hi = (arb(qtext(s)) for s in pair)
    return lo.union(hi)


def bands(method,bits,row):
    ctx.prec = bits
    u,residual,_,_ = polynomial(read(FIT),7)
    products = [u*u,u*residual,residual*residual]
    max_i,max_j = (max(v) for v in zip(*(p.degrees() for p in products)))
    recorded = row['checks'][method]['intervals']
    norm = as_ball(recorded['norm'])
    bias = as_ball(recorded['cross'])/norm
    total = as_ball(recorded['variance'])*norm
    previous = [arb(0)]*3
    fractions = {}
    cumulative = arb(0)
    lower = 'arc'
    for upper in ('2','3','4','5','6','13/2','27/4','7'):
        moments = Moments(qtext(upper),int(max_i),int(max_j),method)
        current = [moments.integrate(p) for p in products]
        n,c,e = [a-b for a,b in zip(current,previous)]
        energy = e-2*bias*c+bias*bias*n
        assert n>0 and energy>0
        cumulative += energy
        fractions[f'{lower} to {upper}'] = list(map(str,endpoints(energy/total)))
        lower,previous = upper,current
    assert cumulative.overlaps(total)
    return fractions


def main():
    row = read(WITNESS)
    screen = read(DECISION)
    assert row['sha256']==digest(FIT)==screen['candidate_sha256'] and digest(WITNESS)==screen['witness_sha256']
    by_method = {name:bands(name,bits,row) for name,bits in METHODS}
    hulls = {}
    for k in next(iter(by_method.values())):
        intervals = [tuple(map(F,v[k])) for v in by_method.values()]
        assert max(v[0] for v in intervals)<=min(v[1] for v in intervals)
        hulls[k] = [min(v[0] for v in intervals),max(v[1] for v in intervals)]
    assert sum(v[0] for v in hulls.values())<=1<=sum(v[1] for v in hulls.values())
    save(OUT/'residual_by_height.json',dict(trial_sha256=digest(FIT),screen_sha256=digest(DECISION),
         witness_sha256=digest(WITNESS),source_sha256=digest(__file__),quantity='fraction of centered squared residual',
         methods=by_method,hulls={k:list(map(str,v)) for k,v in hulls.items()}))
    print({k:float(v[1])*100 for k,v in hulls.items()})


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions.')
    main()
