"""Full-spectrum gravitational Hecke means for the three modular packets."""
import argparse
from fractions import Fraction as F
from math import gcd

import initial_packet_weights as base
from flint import acb, arb, ctx
from check_height_current import intersection, subtract
from height_current_spectrum import DIR, EXT, HIGH, LOW, interval, write_or_check
from packet_scattering import DEST, PACKETS, TIMES, amplitudes, evolve, published
from phase_packet_weights import FIRST
from phase_published_modes import PHASE, RECORDS
from two_detector_balance import load_lines

PRIMES = (2, 3, 5)
RULES = ("elementary", "kim_sarnak")
OUT = DEST / "three_prime_certificate.json"


def box(pair):
    lo, hi = map(F, pair)
    assert lo <= hi
    return lo, hi


def meet(left, right):
    lo, hi = max(left[0], right[0]), min(left[1], right[1])
    assert lo <= hi
    return lo, hi


def product(left, right):
    ends = [a*b for a in left for b in right]
    return min(ends), max(ends)


def squared(pair):
    lo, hi = pair
    return (0 if lo <= 0 <= hi else min(lo*lo, hi*hi), max(lo*lo, hi*hi))


def positive_divisor(numerator, denominator):
    lo, hi = denominator
    assert 0 < lo <= hi
    return product(numerator, (1/hi, 1/lo))


def operator_bounds(p):
    # Every endpoint used in the final means is rational. Check the root
    # inequalities exactly, including the direction of the reciprocal.
    root_lo = base.sqrt_bounds(F(p))[0]
    assert 0 < root_lo and root_lo**2 <= p
    z = base.bounds((arb(p).log()*7/64).exp())[1]
    assert z > 1 and z**64 >= p**7
    return dict(elementary=(p+1)/root_lo, kim_sarnak=z+1/z)


def audited_coefficients(geometry):
    records = sum((base.load(k)["rows"] for k in (LOW, RECORDS, HIGH)), [])
    assert [r["nspec"] for r in records] == list(range(1,len(records)+1))
    assert all(r["symmetry"] in (0,1) for r in records)
    spectral = [(F(r["r"])-F(r["dr"]), F(r["r"])+F(r["dr"])) for r in records]
    assert all(0 < a <= b for a,b in spectral)
    assert all(x[1]<y[0] for x,y in zip(spectral,spectral[1:]))
    raw = published()[:40]
    assert geometry["prime_order"] == list(PRIMES) and geometry["count"] == 8
    coefficients, checks = [], 0
    for j, record in enumerate(raw):
        centers = list(map(F,record["coeffs"].strip("{}").split(",")))
        errors = list(map(F,record["errs"].strip("{}").split(",")))
        assert len(centers) == len(errors) == 24 and min(errors) >= 0
        a = {n:(v-e,v+e) for n,(v,e) in enumerate(zip(centers,errors),1)}
        meet(a[1],(1,1))
        level = spectral[record["nspec"]-1]
        if j<8:
            meet((level[0]**2+F(1,4),level[1]**2+F(1,4)),box(geometry["eigenvalue_intervals"][j]))
        # a_p a_n = a_pn + [p divides n] a_(n/p), with a_1=1.
        for p in PRIMES:
            for n in range(2,24//p+1):
                correction = a[n//p] if gcd(n,p)>1 else (0,0)
                meet(product(a[p],a[n]),base.add_intervals([a[p*n],correction]))
                checks += 1
        ap = {p: meet(a[p],box(geometry["coefficient_intervals"][j][i])) if j<8 else a[p]
              for i,p in enumerate(PRIMES)}
        coefficients.append(ap)
    return raw, coefficients, checks


def geometric_means(geometry, bounds):
    results = {}
    for name, key in PACKETS.items():
        data = base.load(FIRST if key=="plain" else PHASE)
        weights = [box(row["conserved_weight"]) for row in data["modes"]]
        assert [row["mode"] for row in data["modes"]] == list(range(1,9))
        theta = box(data["remaining_conserved"])[1]
        row = {}
        for i,p in enumerate(PRIMES):
            captured = base.add_intervals([product(w,box(a[i])) for w,a in
                                          zip(weights,geometry["coefficient_intervals"])])
            row[str(p)] = {k:base.display((captured[0]-theta*m,captured[1]+theta*m))
                           for k,m in bounds[p].items()}
        results[name] = row
    return results


def propagated_checks(rows, c, ap, means):
    r = [interval(row["r"]) for row in rows]
    eigen = {p:[interval(a[p]) for a in ap] for p in PRIMES}
    for t in TIMES:
        v = evolve(c,r,t)
        weights = [rr*(z.conjugate()*z).real for rr,z in zip(r,v)]
        norm = sum(weights)
        assert norm > 0
        for p in PRIMES:
            computed = sum(w*a for w,a in zip(weights,eigen[p]))/norm
            meet(base.bounds(computed),means[p])


def projection(control, higher, raw, coeffs, bounds):
    data = load_lines(DIR,higher,control)
    rows = data["modes"]
    n = len(rows)
    assert n == (40 if higher else 20)
    assert [row["mode"] for row in rows] == list(range(1,n+1))
    assert [row["label"] for row in rows] == [row["maass_label"] for row in raw[:n]]
    for trace,record in zip(rows,raw):
        assert box(trace["r"]) == (F(record["r"])-F(record["dr"]),F(record["r"])+F(record["dr"]))
    if higher:
        suffix = "_control" if control else ""
        rec = base.load(DIR/("current_higher"+suffix+".json"))
        assert rec["traces_sha256"] == base.digest(DIR/("traces"+suffix+".json"))
        assert rec["higher_traces_sha256"] == base.digest(DIR/("traces_higher"+suffix+".json"))
        budgets = rec["remaining_moments"]
    else:
        budgets = {k:v["final"] for k,v in base.load(EXT)["summary"].items()}
    results = {}
    for name,key in PACKETS.items():
        weights = []
        for row in rows:
            spatial = base.add_intervals([squared(box(pair)) for pair in row[key]])
            weights.append(product(spatial,box(row["r"])))
        total = base.add_intervals(weights)
        m1_lo,m1_hi = box(budgets[key]["remaining_frequency_first_moment"])
        theta = meet((m1_lo/(m1_lo+total[1]),m1_hi/(m1_hi+total[0])),
                     box(budgets[key]["remaining_conserved"]))
        assert 0 < theta[0] <= theta[1] < 1
        prime_rows, means = {}, {}
        for p in PRIMES:
            terms = [product(w,a[p]) for w,a in zip(weights,coeffs)]
            lo,hi = positive_divisor(base.add_intervals(terms),total)
            means[p] = (lo,hi)
            prime_rows[str(p)] = dict(projected=base.display((lo,hi)))
            for rule,m in bounds[p].items():
                assert -m <= lo <= hi <= m
                u = theta[1]
                prime_rows[str(p)][rule] = base.display(((1-u)*lo-u*m,(1-u)*hi+u*m))
        propagated_checks(rows,amplitudes(rows,name),coeffs[:n],means)
        results[name] = dict(omitted_charge=base.display(theta),primes=prime_rows)
    assert results["toward"] == results["away"]
    return results


def calculate():
    ctx.prec = 320
    geometry = base.load(base.COUNT)
    bounds = {p:operator_bounds(p) for p in PRIMES}
    raw, coeffs, checks = audited_coefficients(geometry)
    geometric = geometric_means(geometry,bounds)
    cases = {}
    for higher in (False,True):
        n = 40 if higher else 20
        cases[str(n)] = {key:projection(control,higher,raw,coeffs,bounds)
                         for control,key in ((False,"primary"),(True,"control"))}
    previous = base.load(DEST/"comparison.json")["hecke"]
    result = {}
    for name in PACKETS:
        result[name] = {}
        for p in map(str,PRIMES):
            row = {}
            for label in ("20","40"):
                grids = [c[name]["primes"][p] for c in cases[label].values()]
                row[label] = {k:intersection(*(g[k] for g in grids)) for k in ("projected",*RULES)}
                if p=="2":
                    intersection(row[label]["projected"],previous[name][label]["projected"])
                    intersection(row[label]["elementary"],previous[name][label]["all_modes"])
            row["full"] = intersection(*(row[n][rule] for n in ("20","40") for rule in RULES),
                                       *(geometric[name][p].values()))
            result[name][p] = row
    assert result["away"] == result["toward"]
    change = {p:subtract(row["full"],result["original"][p]["full"]) for p,row in result["toward"].items()}
    files = [base.COUNT,FIRST,PHASE,LOW,RECORDS,HIGH,EXT,DEST/"comparison.json",
             DIR/"current_higher.json",DIR/"current_higher_control.json",
             *sorted(DIR.glob("traces*.json")),"packet_three_prime_protocol.txt"]
    return dict(primes=list(PRIMES),geometric_eight=geometric,grid_witnesses=cases,packets=result,
                either_kick_minus_original=change,conjugate_kick_difference_exact=[0,0],
                operator_bounds_upper={str(p):{k:base.display((m,m))[1] for k,m in b.items()}
                                       for p,b in bounds.items()},
                checks=dict(geometry_coefficients=24,coefficient_identities=checks,
                            propagated_means=2*2*len(PACKETS)*len(PRIMES)*len(TIMES),
                            times=list(map(str,TIMES)),prior_prime_two_overlap=True),
                sources={str((base.ROOT/f).relative_to(base.ROOT)):base.digest(f) for f in files})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable verification assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = calculate()
    write_or_check(OUT,result,args.check)
    for name,primes in result["packets"].items():
        print(name,{p:row["full"] for p,row in primes.items()})
    print("Changes",result["either_kick_minus_original"])
