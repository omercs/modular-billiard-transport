"""Post-certificate comparisons for the residual-fit pilot, including the frozen Fourier holdout."""
from fractions import Fraction as F
from pathlib import Path
from unittest.mock import patch

import check_eighth_full as grids
from check_odd_prime import read, rational
from certify_odd_prime import digest, save
from eighth_richer_pilot import COMPARE, CONFIG, FIT, OUT, PILOT, datafile
from spectral_audit.heat_and_hecke import budget, exp_negative, trace_inputs, weighted_checks


def compare():
    path=PILOT/'certificate.json';cert=read(path);prior=Path('results_eighth_p5/eight_state_summary.json')
    table=read(prior); compare_path=PILOT/'comparison.json'; allsig=read(Path('results_eighth_p5/state_eight_signature.json'))
    assert cert['config_hash']==digest(CONFIG) and cert['candidate_hash']==digest(FIT)
    assert cert['projection_source']==digest(COMPARE)
    assert all(digest(PILOT/f)==h for f,h in cert['patch_hashes'].items())
    frozen=allsig['coefficients'][0];old=read(Path(frozen['certificate']))
    assert digest(Path(frozen['certificate']))==frozen['sha256'] and old['coefficient_interval']==table['coefficient_intervals'][7][0]
    oldl,oldh=map(F,old['coefficient_interval']);lo,hi=map(F,cert['coefficient_interval'])
    assert oldl<lo<hi<oldh
    f=F(table['eighth_fourier_holdout']['coefficients'][0]);discrepancy=max(lo-f,0,f-hi)
    lambda_fit=F(table['eighth_fourier_holdout']['lambda_estimate'])
    lambda_l,lambda_h=map(F,read(COMPARE)['richer']['eigenvalue_interval'])
    cfg=read(CONFIG); midpoint=sum(map(F,cert['expectation_intervals']['x']))/2
    rows=[read(datafile('x',i)) for i in range(9)]
    with patch.multiple(grids,CANDIDATE=FIT,OUT=PILOT):
        diagnostics=grids.numerical_checks(cfg['patches'],[(rational(r['lower']),rational(r['upper'])) for r in rows],float(midpoint))
    report=dict(certificate_sha256=digest(path),previous_certificate_sha256=frozen['sha256'],
                prior_interval=old['coefficient_interval'],new_interval=cert['coefficient_interval'],
                new_width=str(hi-lo),old_over_new=float((oldh-oldl)/(hi-lo)),
                fourier_estimate=float(f),fourier_exact_as_stored=str(f),fourier_inside=lo<=f<=hi,
                distance_to_interval=str(discrepancy),distance_in_new_widths=float(discrepancy/(hi-lo)),
                fourier_lambda_estimate=float(lambda_fit),fourier_lambda_inside=lambda_l<=lambda_fit<=lambda_h,
                fourier_lambda_distance=str(max(lambda_l-lambda_fit,0,lambda_fit-lambda_h)),
                independent_patch_grids=diagnostics)
    save(compare_path,report)
    table['coefficient_intervals'][7][0]=cert['coefficient_interval']
    table['eigenvalue_intervals'][7]=read(COMPARE)['richer']['eigenvalue_interval']
    traces,_=trace_inputs(); checks=weighted_checks(traces,table)
    assert len(checks)==9 and 0<budget(traces,table['eigenvalue_intervals'],16)[1]<exp_negative(F('459.26')/16)[0]
    save(OUT/'weighted_traces.json',checks)
    newtable={k:table[k] for k in ['prime_order','whole_domain','eigenvalue_intervals','coefficient_intervals','eighth_fourier_holdout']}
    newtable.update(count=8,count_through='459.26',previous_table=str(prior),previous_table_hash=digest(prior),
                    changed_eigenvalue=8,changed_coefficient=[8,2],sources={str(p):digest(p) for p in
                    [COMPARE,path,compare_path,OUT/'weighted_traces.json']},
                    state_eight_coefficient_certificates=[dict(prime=r['prime'],path=str(p),sha256=digest(p)) for r,p in
                    zip(allsig['coefficients'],[path]+[Path(s['certificate']) for s in allsig['coefficients'][1:]])])
    save(OUT/'eight_state_summary.json',newtable)
    print(cert['coefficient_interval'],report['old_over_new'],float(discrepancy),report['distance_in_new_widths'],len(checks))
    print('grid estimates',[g['expectation'] for g in diagnostics['grids']])


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run with assertions enabled')
    compare()
