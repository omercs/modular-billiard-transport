"""Benchmark four state-eight tail treatments in fresh, balanced serial processes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import flint
from run_state8_fourier_refinement import save

ROOT = Path(__file__).resolve().parent
SOURCES = ("state8_fixed_walls.py","state8_fourier_interval.py","state8_split_tail.py")
ORDERS = ("ABDC","BCAD","CDBA","DACB")


def suite(out):
    out.mkdir(parents=True,exist_ok=False)
    names = (*SOURCES,"state8_split_tail_protocol.txt",Path(__file__).name,"run_state8_fourier_refinement.py")
    hashes = {n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in names}
    arch = json.loads((ROOT/"results_state8_fixed_walls/environment.json").read_text())
    assert all(hashes[k]==arch["source_sha256"][k] for k in SOURCES[:2])
    save(out/"environment.json",dict(os=platform.system(),release=platform.release(),arch=platform.machine(),
         python=platform.python_version(),python_flint=flint.__version__,flint=flint.__FLINT_VERSION__,
         workers=1,orders=ORDERS,source_sha256=hashes))
    env = dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1")
    env.pop("PYTHONPATH",None)
    entry = "import sys,runpy;sys.path.insert(0,'.');runpy.run_path('state8_split_tail.py',run_name='__main__')"
    failures = []
    for block,order in enumerate(ORDERS,1):
        for slot,case in enumerate(order,1):
            label=f"{case}_r{block}"
            with TemporaryDirectory(prefix="state8-tail-") as temp:
                for name in SOURCES:
                    shutil.copyfile(ROOT/name,Path(temp)/name)
                start=perf_counter()
                proc=subprocess.run([sys.executable,"-I","-B","-c",entry,case,"certificate.json"],
                                    cwd=temp,env=env,capture_output=True,text=True)
                seconds=perf_counter()-start
                if proc.returncode:
                    save(out/(label+"_failure.json"),dict(stderr=proc.stderr,stdout=proc.stdout,seconds=seconds))
                    failures.append(label)
                    continue
                run=json.loads((Path(temp)/"certificate.json").read_text())
            run.update(process_wall_seconds=seconds,startup_seconds=run.pop("monotonic_start")-start,
                       block=block,slot=slot)
            save(out/(label+".json"),run)
            print(label,format(seconds,".3f"),flush=True)
    if failures:
        raise ArithmeticError(f"Missing certificates for {failures}")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    suite(parser.parse_args().output)
