"""Geometry-only seventh Ritz state and comparison with the saved trace prediction."""
import argparse
from pathlib import Path
from fractions import Fraction as F
from polynomial_quasimode import solve
from certify_quasimode import verify
from certify_odd_prime import save,digest
from check_selberg_geometry import ROOT,read

PATH=ROOT/'candidate_seven_Y7_18x48.json'


def main(verify_only=False):
    if not verify_only:
        candidate=solve(18,48,7.,7,'svd',1e-11)
        save(PATH,candidate)
    pred=read(ROOT/'seventh_prediction.json')
    a,b=map(F,pred['seventh_strict_interval'])
    intervals=[]
    for method,bits in [('recurrence',768),('hypergeometric',1024)]:
        r=verify(PATH,bits,method,index=6,output=ROOT/f'seventh_residual_{method}.json')
        lo,hi=map(F,r['lambda_interval'])
        assert a<lo<hi<b
        intervals.append(r['lambda_interval'])
    assert intervals[0]==intervals[1]
    save(ROOT/'seventh_witness.json',dict(candidate_sha256=digest(PATH),index=6,
          prediction_sha256=digest(ROOT/'seventh_prediction.json'),lambda_interval=intervals[0],
          result='Seventh independently constructed residual enclosure inside prior unique trace window.'))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify-only',action='store_true')
    main(ap.parse_args().verify_only)
