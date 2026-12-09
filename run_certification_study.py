"""Reproduce the bounded construction study and six existence enclosures.

No published spectral values or old experiment outputs are read. Fixed choices
below reflect this session's exploratory study, not an a-priori optimal basis.
"""
import argparse,json,time
from pathlib import Path
from polynomial_quasimode import solve
from certify_quasimode import verify

SELECTION=[('candidate_Y5_12x30.json',0),
 ('candidate_svd_Y6_16x42_states6.json',1),
 ('candidate_svd_Y6_16x42_states6.json',2),
 ('candidate_svd_Y7_18x48_states6.json',3),
 ('candidate_svd_Y7_18x48_states6.json',4),
 ('candidate_svd_Y7_18x48_states6.json',5)]


def certificates(out):
    out=Path(out);records=[]
    for label,(name,index) in enumerate(SELECTION,1):
        cert=verify(out/name,index=index,output=out/f'state_{label}_certificate.json')
        records.append(dict(label=label,candidate=name,index=index,
            lambda_interval=cert['lambda_interval'],r_interval=cert['r_interval'],
            radius_upper_decimal=cert['radius_upper_decimal']))
    (out/'certified_intervals.json').write_text(json.dumps(records,indent=2)+'\n')
    return records


def main(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);records=[]
    jobs=[]
    for Y in [4.,5.]:
        for nx,ny in [(6,12),(8,18),(10,24),(12,30)]:
            jobs.append((f'candidate_Y{int(Y)}_{nx}x{ny}.json',Y,nx,ny,1,'generalized',1e-11))
    for Y,nx,ny,count in [(5.,14,36,1),(5.,16,42,1),(5.,12,30,6),
        (6.,12,30,6),(6.,12,36,6),(6.,14,36,6),(6.,16,42,6),
        (7.,12,36,6),(7.,16,42,6),(7.,18,48,6)]:
        jobs.append((f'candidate_Y{int(Y)}_{nx}x{ny}_states{count}.json',Y,nx,ny,count,'generalized',1e-11))
    for Y,nx,ny in [(6.,16,42),(6.,18,48),(7.,18,48),(7.,20,54)]:
        jobs.append((f'candidate_svd_Y{int(Y)}_{nx}x{ny}_states6.json',Y,nx,ny,6,'svd',1e-11))
    for Y in [6.,7.]:
        for cutoff in [1e-8,1e-7]:
            jobs.append((f'candidate_svd_Y{int(Y)}_18x48_cut{cutoff:.0e}.json',Y,18,48,6,'svd',cutoff))
    for name,Y,nx,ny,count,method,cutoff in jobs:
        start=time.monotonic();row=dict(file=name,Y=Y,nx=nx,ny=ny,count=count,method=method,threshold=cutoff)
        try:
            candidate=solve(nx,ny,Y,count,method,cutoff)
            (out/name).write_text(json.dumps(candidate,indent=2)+'\n')
            row.update(status='candidate',conditioning=candidate['conditioning'],
                mus=[s['mu'] for s in candidate['states']],
                floating_residual_bounds=[s['floating_residual_bound'] for s in candidate['states']])
        except Exception as exc:
            row.update(status='construction failed',error=str(exc))
        row['seconds']=time.monotonic()-start;records.append(row)
        print(name,row['status'],flush=True)
    (out/'all_candidate_study.json').write_text(json.dumps(records,indent=2)+'\n')
    certificates(out)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='reproduced_certification')
    ap.add_argument('--verify-only',action='store_true')
    a=ap.parse_args()
    if a.verify_only:certificates(a.output)
    else:main(a.output)
