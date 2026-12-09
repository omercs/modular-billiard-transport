"""Run the blind job in a fresh source directory; compare hashes or save a new run."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parent
FROZEN=ROOT/'results_eighth_fourier_precision'
SOURCES=['maass_experiment.py','fourier_precision_kernel.py','eighth_fourier_precision.py','eighth_fourier_precision_protocol.txt']


def run(destination,workers):
    with tempfile.TemporaryDirectory() as src:
        for name in SOURCES:shutil.copyfile(ROOT/name,Path(src)/name)
        subprocess.run([sys.executable,'eighth_fourier_precision.py',str(destination),'--workers',str(workers)],
                       env={**os.environ,'PYTHONPATH':str(ROOT/'.cert-deps')},cwd=src,check=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path);parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    if args.output:
        run(args.output.resolve(),args.workers)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            replay=Path(tmp);run(replay,args.workers)
            seal=json.loads((FROZEN/'seal.json').read_bytes());names=['seal.json',*seal['files']]
            for name in names:
                assert (replay/name).read_bytes()==(FROZEN/name).read_bytes(),name
            print('Fresh run matched all five frozen files. Seal SHA-256',sha256((replay/'seal.json').read_bytes()).hexdigest())
