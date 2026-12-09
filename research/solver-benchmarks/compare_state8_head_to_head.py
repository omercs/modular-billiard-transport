"""Post-fit arithmetic, timing and held-out checks for the two state-eight routes."""
import json
from hashlib import sha256
from statistics import median
from decimal import Decimal, localcontext, ROUND_FLOOR, ROUND_CEILING
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results_state8_head_to_head'


def read(path):
    return json.loads(path.read_text())


def decimal(q, direction):
    with localcontext() as ctx:
        ctx.prec = 100
        return str((Decimal(q.numerator)/Decimal(q.denominator)).quantize(Decimal('1e-24'),rounding=direction))


def display(pair):
    return [decimal(pair[0],ROUND_FLOOR), decimal(pair[1],ROUND_CEILING)]


def common_width(interval, target):
    lo,hi = interval
    if hi-lo == target:
        return interval
    center = F(round((lo+hi)/2*10**22),10**22)
    candidate = center-target/2, center+target/2
    if not candidate[0] <= lo <= hi <= candidate[1]:
        center = (lo+hi)/2
    return center-target/2,center+target/2


def compare(fourier_label='fourier_primary', confirm_label='fourier_confirmation'):
    poly = read(OUT/'polynomial.json')
    fourier = read(OUT/f'{fourier_label}.json')
    confirm = read(OUT/f'{confirm_label}.json')
    ref = read(ROOT/'reference_comparison/state8_widths.json')
    rows = {}
    for name,key,known,max_width in [('lambda','lambda','lambda_8','8.701e-17'),('a5','a5','a_5','8.91e-17')]:
        p = list(map(F,poly[key+'_interval']))
        f = list(map(F,fourier[key+'_exact']))
        second = list(map(F,confirm[key+'_exact']))
        literature = list(map(F,ref[known]['published_interval_exact']))
        cap = F(max_width)
        for interval in (p,f,second):
            assert 0 < interval[1]-interval[0] <= cap
            assert interval[0] <= literature[0] <= literature[1] <= interval[1]
        match = common_width(f,cap)
        assert match[0]<=f[0]<=f[1]<=match[1] and match[1]-match[0]==cap
        assert max(p[0],match[0]) <= min(p[1],match[1])
        shown=display(f)
        assert F(shown[0])<=f[0] and f[1]<=F(shown[1])
        rows[name] = dict(target=max_width,polynomial=poly[key+'_interval'],fourier_outward=display(f),
                          native_fourier_width=float(f[1]-f[0]),native_confirmation_width=float(second[1]-second[0]),
                          fourier_at_common_width=list(map(str,match)),fourier_at_common_width_decimal=display(match),
                          common_interval_overlap=True,published_interval_contained_by_all=True)
    repeat_seconds=[fourier['process_wall_seconds']]
    controls={}
    for label in ['fourier_repeat_2','fourier_repeat_3','fourier_modes16','fourier_nodes40']:
        run=read(OUT/f'{label}.json')
        if label.startswith('fourier_repeat'):
            assert all(run[k]==fourier[k] for k in ('lambda_exact','a5_exact','source_sha256'))
            repeat_seconds.append(run['process_wall_seconds'])
        else:
            for key,external,target in [('lambda','lambda_8','8.701e-17'),('a5','a_5','8.91e-17')]:
                lo,hi=map(F,run[key+'_exact'])
                left,right=map(F,ref[external]['published_interval_exact'])
                assert 0<hi-lo<=F(target) and lo<=left<=right<=hi
            controls[label]=dict(seconds=run['process_wall_seconds'],passed=True)
    inputs=['state8_head_to_head_protocol.txt','state8_head_to_head_fourier_settings.txt',
            'state8_fourier_interval.py','state8_time_fourier.py','state8_time_polynomial.py',
            'state_eight_replay.zip','results_eighth/prediction.json',
            'reference_comparison/state8_widths.json']
    hashes={name:sha256((ROOT/name).read_bytes()).hexdigest() for name in inputs}
    assert hashes['state8_fourier_interval.py']==fourier['source_sha256']==confirm['source_sha256']
    return dict(quantities=rows, input_hashes=hashes, fourier_repeated_seconds=repeat_seconds,
                fourier_median_seconds=median(repeat_seconds),other_successful_settings=controls,polynomial_lambda_seconds=poly['lambda_seconds'],
                fourier_lambda_seconds=fourier['lambda_process_seconds'],
                polynomial_joint_seconds=poly['joint_seconds'],fourier_joint_seconds=fourier['process_wall_seconds'],
                polynomial_over_fourier_joint=poly['joint_seconds']/fourier['process_wall_seconds'],
                polynomial_quadrature_percent_of_native_component_sum=100*float(F(poly['quadrature_width'])/(F(poly['quadrature_width'])+F(poly['projection_width']))),
                fourier_setup_percent_of_joint=100*fourier['setup_seconds']/fourier['process_wall_seconds'],
                fourier_confirmation_seconds=confirm['process_wall_seconds'])


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    result = compare()
    (OUT/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
