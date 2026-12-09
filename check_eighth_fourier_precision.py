"""Score frozen Fourier estimates against the independent geometry-only certificates."""
import argparse
from decimal import Decimal, localcontext
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path('results_eighth_fourier_precision')
REFERENCE=Path('results_eighth_richer')
OLD=Path('results_eighth/eight_state_summary.json')
PRED=Path('results_eighth/prediction.json')


def read(p):return json.loads(Path(p).read_bytes())


def digest(p):return sha256(Path(p).read_bytes()).hexdigest()


def scientific(x):
    with localcontext() as context:
        context.prec=15
        return str(Decimal(x.numerator)/Decimal(x.denominator))


def offset(row1,row2,fields=('level','a2')):
    return {k:scientific(F(row2[k])-F(row1[k])) for k in fields}


def compare(out):
    seal=read(out/'seal.json');assert all(digest(out/k)==v for k,v in seal['files'].items())
    assert all(digest(k)==v for k,v in seal['sources'].items())
    rows=read(out/'contour.json')+read(out/'direct.json'); byid={r['id']:r for r in rows}
    hold=read(out/'holdouts.json');cross=read(out/'crossfits.json');headline=seal['primary']
    assert len(hold['points'])==len(set(map(tuple,hold['points'])))==48
    assert len(rows)==len(byid)==seal['number_of_fits']==23 and set(byid)==set(hold['scores'])
    assert headline=='direct_160_48' and len(seal['sources'])==4
    # Narrow values and prior Fourier estimates first enter here, after integrity checks.
    level_file=REFERENCE/'residual_fit_comparison.json'; coeff_file=REFERENCE/'prime2/certificate.json'
    source=[PRED,OLD,level_file,coeff_file]; historical=read('provenance/manifest_before_eighth_fourier_precision.json')['files']
    assert all(digest(p)==historical[str(p)]['sha256'] for p in source)
    assert read(PRED)['strict_eighth_interval']==seal['window'];c=read(coeff_file);lev=read(level_file)
    assert c['state']==lev['state']==8 and c['prime']==2 and c['projection_source']==digest(level_file)
    target={'level':lev['richer']['eigenvalue_interval'],'a2':c['coefficient_interval']}
    archived=read(OLD)['eighth_fourier_holdout'];old={'level':F(archived['lambda_estimate']),'a2':F(archived['coefficients'][0])}
    results={}
    for row in rows:
        r=row['estimate'];label=row['id']; assert F(r['coefficients'][0])==1 and r['coefficients'][1]==r['a2']
        assert len(r['coefficients'])==row['n'] and F(seal['window'][0])<F(r['level'])<F(seal['window'][1])
        assert abs(F(r['level'])-F(r['r'])**2-F(1,4))<F('2e-13')
        diagnostics={}
        for k,(l,h) in target.items():
            a,b,v=F(l),F(h),F(r[k]); d=max(a-v,v-b,0)
            diagnostics[k]=dict(inside=a<=v<=b,distance_to_interval=scientific(F(d)),
                      distance_in_interval_widths=scientific(F(d)/(b-a)),offset_from_midpoint=scientific(v-(a+b)/2))
        results[label]=dict(estimate={k:r[k] for k in ['r','level','a2','score']},
                            holdout_relative=hold['scores'][label]['relative_error'],diagnostics=diagnostics)
    loose,tight='bounded_1e-08','bounded_1e-14'; ref='contour_32_192_23'
    assert offset(byid[tight]['estimate'],byid[ref]['fixed_seed'])=={'level':'0','a2':'0'}
    pairs=[('search_tolerance',loose,tight),('search_refinement',tight,ref)]
    for n in (32,48):
        anchor=f'contour_{n}_192_23'
        pairs.extend([(f'N{n}_{key}',anchor,case) for key,case in [('order96',f'contour_{n}_96_23'),('order320',f'contour_{n}_320_23'),
                      ('lower_heights',f'contour_{n}_192_19'),('higher_heights',f'contour_{n}_192_27'),('direct_same_bits',f'direct_53_{n}')]])
        pairs.extend([(f'N{n}_working_bits_{a}_to_{b}',f'direct_{a}_{n}',f'direct_{b}_{n}') for a,b in [(53,96),(96,160)]])
    for a,b in [(24,32),(32,40),(40,48),(32,48)]:
        pairs.append((f'modes_{a}_to_{b}',f'direct_160_{a}',f'direct_160_{b}'))
    comparisons={name:dict(start=a,end=b,changes=offset(byid[a]['estimate'],byid[b]['estimate'])) for name,a,b in pairs}
    n32=byid['direct_160_32']['estimate'];n48=byid[headline]['estimate'];switch=cross['32']['at_other_optimized_r'];reverse=cross['48']['at_other_optimized_r']
    def diff(a,b):return F(b['a2'])-F(a['a2'])
    # Both orderings quantify the interaction of r and truncation on a_2.
    assert diff(n32,switch)+diff(switch,n48)==diff(n32,n48)==diff(n32,reverse)+diff(reverse,n48)
    controls=hold['scores'][headline];assert F(controls['relative_error'])<min(F(controls[k]) for k in ('r_plus_1e_3','a2_plus_1e_6'))
    report=dict(seal_sha256=digest(out/'seal.json'),scoring_source=digest(__file__),references={str(p):digest(p) for p in source},
          target_intervals=target,baseline_archived_reproduced={k:F(byid[tight]['estimate'][k])==old[k] for k in target},
          primary=headline,results=results,paired_effects=comparisons,
          a2_truncation_decomposition=dict(total=scientific(diff(n32,n48)),change_r_first=scientific(diff(n32,switch)),
              then_increase_modes=scientific(diff(switch,n48)),increase_modes_first=scientific(diff(n32,reverse)),
              then_change_r=scientific(diff(reverse,n48)),slopes={k:v['da2_dr'] for k,v in cross.items()}),
          holdout_controls=controls,number_inside_both=sum(all(v['inside'] for v in row['diagnostics'].values()) for row in results.values()))
    (out/'comparison.json').write_text(json.dumps(report,indent=2)+'\n');return report


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=ROOT);args=parser.parse_args()
    d=compare(args.output);print('scored',len(d['results']),'primary',d['primary'],'inside both',d['number_inside_both'])
