"""Time the frozen Y=8 route on regenerated data inside a scratch directory."""
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results_state8_head_to_head'
HEIGHT = Path('results_eighth_height8')
PRIME = HEIGHT / 'prime5'


def read(path):
    return json.loads(path.read_text())


def run():
    with TemporaryDirectory(prefix='state8-timed-poly-') as temp:
        with ZipFile(ROOT / 'state_eight_replay.zip') as bundle:
            bundle.extractall(temp)
        work = Path(temp) / 'state_eight_replay'
        for name, expected in read(work / 'SHA256.json').items():
            assert sha256((work / name).read_bytes()).hexdigest() == expected
        candidate = work / HEIGHT / 'candidate_26x72.json'
        old_candidate_hash = sha256(candidate.read_bytes()).hexdigest()
        candidate.unlink()
        for name in ('screen.json', 'bands.json'):
            (work / HEIGHT / name).unlink()
        shutil.rmtree(work / PRIME)
        env = dict(os.environ, PYTHONNOUSERSITE='1', MPLCONFIGDIR=str(work / '.mpl'))
        env.pop('PYTHONPATH', None)
        steps = [('construct', ['eighth_height8_trial.py'], 8),
                 ('spectral_and_bands', ['check_eighth_height8.py'], 8),
                 ('integrate', ['eighth_height8_hecke.py', '--workers', '16'], 1),
                 ('assemble', ['check_eighth_height8_hecke.py'], 1)]
        times = {}
        start = perf_counter()
        for key, args, threads in steps:
            before = perf_counter()
            env.update({k:str(threads) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS')})
            subprocess.run([sys.executable, '-s', '-B', *args], cwd=work, env=env, check=True)
            times[key] = perf_counter()-before
            if key == 'spectral_and_bands':
                eigen_seconds = perf_counter()-start
        elapsed = perf_counter()-start
        screen = read(work / HEIGHT / 'screen.json')
        cert = read(work / PRIME / 'certificate.json')
        candidate_hash = sha256(candidate.read_bytes()).hexdigest()
        assert candidate_hash == cert['trial_hash'] == screen['trial_hash']
        assert len(cert['tile_hashes']) == 356
        widths = []
        for bounds, target in [(screen['eigenvalue_interval'], '8.701e-17'), (cert['coefficient_interval'], '8.91e-17')]:
            lo,hi = map(Fraction,bounds)
            assert 0 < hi-lo <= Fraction(target)
            widths.append(str(hi-lo))
        result = dict(lambda_interval=screen['eigenvalue_interval'], a5_interval=cert['coefficient_interval'],
                      widths=widths, stage_seconds=times, lambda_seconds=eigen_seconds, joint_seconds=elapsed,
                      workers=16, trial_byte_match=candidate_hash==old_candidate_hash, trial_hash=candidate_hash,
                      tile_count=len(cert['tile_hashes']), projection_width=cert['projection_width'],
                      quadrature_width=cert['quadrature_width'])
        OUT.mkdir(exist_ok=True)
        (OUT/'polynomial.json').write_text(json.dumps(result,indent=2)+'\n')
        print(result,flush=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError("Enable assertions")
    run()
