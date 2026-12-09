"""Time the isolated Fourier route, including interpreter startup and output."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'results_state8_head_to_head'


def time_fourier(label, modes, nodes, bits):
    if not label.isidentifier():
        raise ValueError('Use an identifier for the local run label')
    OUT.mkdir(exist_ok=True)
    source = ROOT/'state8_fourier_interval.py'
    env = os.environ.copy()
    env.pop('PYTHONPATH',None)
    env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    with TemporaryDirectory(prefix='state8-fourier-') as temp:
        work = Path(temp)
        shutil.copyfile(source,work/source.name)
        args=[sys.executable,'-I',source.name,'--modes',str(modes),'--nodes',str(nodes),
              '--bits',str(bits),'--trace','--output','certificate.json']
        with (OUT/f'{label}.log').open('w') as log:
            start=perf_counter()
            subprocess.run(args,cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            total=perf_counter()-start
        data=json.loads((work/'certificate.json').read_text())
    startup=data.pop('monotonic_start')-start
    data.update(process_wall_seconds=total,lambda_process_seconds=startup+data['lambda_seconds'],
                startup_seconds=startup,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    (OUT/f'{label}.json').write_text(json.dumps(data,indent=2)+'\n')
    print(label,'joint seconds',total,'lambda seconds',data['lambda_process_seconds'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('label')
    p.add_argument('--modes',type=int,default=20)
    p.add_argument('--nodes',type=int,default=48)
    p.add_argument('--bits',type=int,default=384)
    a=p.parse_args()
    time_fourier(a.label,a.modes,a.nodes,a.bits)
