"""Locate the first unassigned level from heat budgets at two times."""
from certify_quasimode import ctx,arb,qtext,outward_decimal,fraction_of_exact_arb
from certify_odd_prime import save,digest
from check_selberg_geometry import ROOT,read,hull
from selberg_geometric_trace import encode


def decimal(value,upper=False):
    edge=value.upper() if upper else value.lower()
    return outward_decimal(fraction_of_exact_arb(edge),2,upper)


def main():
    ctx.prec=384
    levels=[read('results_second_state/recurrence.json')['first_interval']]
    levels.extend(read(ROOT/f'state_{j}.json')['lambda_interval'] for j in range(2,7))
    tails={}
    for d in (16,20):
        l,h=hull(d,1)
        low=arb(qtext(str(l)))-sum((-arb(qtext(s[0]))/d).exp() for s in levels)
        high=arb(qtext(str(h)))-sum((-arb(qtext(s[1]))/d).exp() for s in levels)
        assert low>0 and high>0
        tails[d]=(low.lower(),high.upper())
    low=-16*tails[16][1].log()
    high=-80*(tails[16][0]/tails[20][1]).log()
    eighth=-16*(tails[16][1]-(-high/16).exp()).log()
    l,h,e=decimal(low),decimal(high,True),decimal(eighth)
    assert tails[16][1]<(-arb(qtext(l))/16).exp()
    assert tails[16][0]/tails[20][1]>(-arb(qtext(h))/80).exp()
    assert tails[16][1]-(-high/16).exp()<(-arb(qtext(e))/16).exp()
    assert arb(qtext(e))>arb(qtext(h))
    out=dict(seventh_strict_interval=[l,h],eighth_strict_lower=e,known_levels=levels,
             count_sha256=digest(ROOT/'count_and_validation.json'),
             remaining_traces={str(d):encode(a.union(b)) for d,(a,b) in tails.items()},
             scope='One more simple odd eigenvalue, inferred from traces before computing its wavefunction.')
    save(ROOT/'seventh_prediction.json',out)
    print(l,h,e)


if __name__=='__main__':
    main()
