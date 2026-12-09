"""Exact-fraction comparison of the independent result with both archived orders."""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json

BASE = Path('results_eighth_richer/prime5')
OUT = Path('results_eighth_richer/prime5_piece10_independent')
CERT_PIN = '4a1dfcd9b41e5b5a5b17670bd0c8b44bfa096ddda8e98ca4a746251553b5300b'


def load(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ends(row):
    return [F(*(int(k) for k in row[label])) for label in ('lower','upper')]


def compare(a,b):
    lo,hi = max(a[0],b[0]),min(a[1],b[1])
    return dict(overlap=lo<=hi,intersection=list(map(str,(lo,hi))) if lo<=hi else None,
                separation=str(max(F(0),lo-hi)),independent_contained=b[0]<=a[0]<=a[1]<=b[1],
                margin_lower=str(a[0]-b[0]),margin_upper=str(b[1]-a[1]),
                midpoint_difference=str((sum(a)-sum(b))/2),
                archive_width=str(b[1]-b[0]),width_ratio=str((b[1]-b[0])/(a[1]-a[0])))


def main():
    path = BASE/'certificate.json'
    assert sha(path)==CERT_PIN
    cert = load(path)
    config = load(BASE/'configuration.json')
    assert sha(BASE/'configuration.json')==cert['config_hash']
    cell, = [p for p in config['geometry']['patches'] if p['name']=='p5_10']
    assert cell == dict(term=0,matrix=[1,-5,1,0],sign=1,x=['1/5','1/2'],
                        low=['0','5','0'],high=['0','10','0'],name='p5_10')
    sources = {}
    def verified(p,digest):
        assert sha(p)==digest
        sources[str(p)] = digest
        return load(p)
    reverse = verified(BASE/'t/p5_10.json',cert['patch_hashes']['t/p5_10.json'])
    assert reverse['patch']==cell and reverse['order']=='t' and reverse['bits']==384
    refinement = cert['refinement']
    chunks = []
    for i in range(8):
        key = f'refinement_p5_10/x_{i:02d}.json'
        r = verified(BASE/key,refinement['subpatch_hashes'][key])
        left = F(1,5)+F(3,80)*i
        sub = dict(cell,x=list(map(str,(left,left+F(3,80)))))
        assert (r['patch'],r['order'],r['bits'],r['candidate_sha256'])==(sub,'x',384,cert['trial_hash'])
        chunks.append(ends(r))
    forward = [sum(v[i] for v in chunks) for i in range(2)]
    assert forward == list(map(F,refinement['refined_bounds']))
    archive = dict(refined_x=forward,t_outer=ends(reverse))
    independent = {}
    for bits in (256,320):
        p = OUT/f'enclosure_{bits}.json'
        data = load(p)
        sources[str(p)] = sha(p)
        assert data['program_sha256']==sha('piece10_independent.py') and data['protocol_sha256']==sha('piece10_independent_protocol.txt')
        assert data['trial_sha256']==reverse['candidate_sha256']==cert['trial_hash']
        assert (data['state'],data['prime'],data['piece'],data['bits'])==(8,5,'p5_10',bits)
        independent[str(bits)] = list(map(F,data['enclosure']))
    primary = independent['256']
    results = {k:compare(primary,v) for k,v in archive.items()}
    triple_lo = max(primary[0],forward[0],archive['t_outer'][0])
    triple_hi = min(primary[1],forward[1],archive['t_outer'][1])
    projection = F(cert['width_from_projection'])
    quadrature = F(cert['width_from_quadrature'])
    published = F(cert['coefficient_width'])
    M = F(cert['operator_norm_upper'])
    leakage = F(cert['squared_leakage_upper'])
    dQ = F(cert['expectation_width'])
    assert projection+quadrature==F(cert['coefficient_exact'][1])-F(cert['coefficient_exact'][0])
    assert projection==2*M*leakage/(1-leakage) and quadrature==dQ/(1-leakage)
    # Reserve two last-place units for outward reporting (18 places).
    target = published/10
    allowance = F(2,10**18)
    t_max = (target-allowance-dQ)/(2*M+target-allowance)
    assert 0<t_max<leakage and (2*M*t_max+dQ)/(1-t_max)+allowance==target
    # Measure the benefit of this cell alone using the published two-order
    # rule. Keep the official certificate frozen and replay its old totals.
    setup = verified(BASE/'area_and_moments.json',cert['area_and_moments_hash'])
    den = [n*r for n in map(F,setup['norm']) for r in map(F,cert['sqrt5_interval'])]
    assert min(den)>0
    tighter = []
    for order in ('x','t'):
        raw = []
        for patch in config['geometry']['patches']:
            key = f"{order}/{patch['name']}.json"
            v = ends(verified(BASE/key,cert['patch_hashes'][key]))
            if patch['name']=='p5_10' and order=='x':
                v = forward
            raw.append(v)
        def normalize(parts):
            a,b = [sum(pair[k] for pair in parts) for k in (0,1)]
            corners = [q/d for q in (a,b) for d in den]
            return min(corners),max(corners)
        assert normalize(raw)==tuple(map(F,cert['expectation_by_order'][order]))
        index, = [i for i,p in enumerate(config['geometry']['patches']) if p['name']=='p5_10']
        raw[index] = primary
        tighter.append(normalize(raw))
    new_dQ = max(v[1] for v in tighter)-min(v[0] for v in tighter)
    update_width = (2*M*leakage+new_dQ)/(1-leakage)
    summary = dict(program_sha256=sha(__file__),certificate_sha256=CERT_PIN,source_sha256=sources,
                   quantity='raw signed numerator integral on p5_10',primary_bits=256,
                   primary=list(map(str,primary)),archived={k:list(map(str,v)) for k,v in archive.items()},
                   comparisons=results,triple_intersection=list(map(str,(triple_lo,triple_hi))) if triple_lo<=triple_hi else None,
                   repeat_320_against_256=compare(independent['320'],primary),
                   coefficient_budget=dict(unrounded_width=str(projection+quadrature),projection_width=str(projection),
                                           quadrature_width=str(quadrature),quadrature_fraction=str(quadrature/(projection+quadrature)),
                                           published_width=str(published),tenfold_target=str(target),
                                           width_with_only_this_cell_replaced=str(update_width),
                                           relative_gain_this_cell=str(1-update_width/(projection+quadrature)),
                                           leakage_now=str(leakage),leakage_sufficient=str(t_max),
                                           leakage_reduction_factor=str(leakage/t_max)),
                   coverage=dict(prime5_second_library=1,prime5_total=43,prime5_remaining=42,
                                 three_primes_second_library=1,three_primes_total=9+19+43,three_primes_remaining=70))
    temp = OUT/'comparisons.tmp'
    temp.write_text(json.dumps(summary,indent=2)+'\n')
    temp.replace(OUT/'comparisons.json')
    for k,v in results.items():
        print(k,'overlap',v['overlap'],'contained',v['independent_contained'],'width ratio',float(F(v['width_ratio'])))
    print('repeat overlap',summary['repeat_320_against_256']['overlap'],'target leakage',float(t_max))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions for the exact comparison.')
    main()
