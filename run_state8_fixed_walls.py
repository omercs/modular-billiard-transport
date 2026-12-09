"""Run the square regression and balanced single-host fixed-wall timing experiment."""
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
BLOCKS = ((22,20),(20,22),(20,22),(22,20))


def measure(out,label,modes,method,legacy=False):
    source = "state8_fourier_refinement.py" if legacy else "state8_fixed_walls.py"
    args = [str(modes),"52","384","tight"] if legacy else [str(modes),method]
    entry = f"import sys,runpy;sys.path.insert(0,'.');runpy.run_path('{source}',run_name='__main__')"
    cmd = [sys.executable,"-I","-B","-c",entry,*args,"result.json"]
    env = dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1")
    env.pop("PYTHONPATH",None)
    with TemporaryDirectory(prefix="fixed-wall-") as tmp:
        for name in (source,"state8_fourier_interval.py"):
            shutil.copyfile(ROOT/name,Path(tmp)/name)
        start = perf_counter()
        proc = subprocess.run(cmd,cwd=tmp,env=env,capture_output=True,text=True)
        wall = perf_counter()-start
        if proc.returncode:
            save(out/(label+"_failure.json"),dict(stderr=proc.stderr,stdout=proc.stdout,seconds=wall))
            raise RuntimeError(f"{label}: {proc.stderr}")
        record = json.loads((Path(tmp)/"result.json").read_text())
    record["startup_seconds"] = record.pop("monotonic_start")-start
    record["process_wall_seconds"] = wall
    save(out/(label+".json"),record)
    print(label,format(wall,".3f"),flush=True)
    return record


def check_direct(reference,candidate):
    assert all(candidate[key]==reference[key] for key in ("r_origin","tail_upper","interpolation_upper"))
    assert len(reference["history"])==len(candidate["history"])==8
    for old,new in zip(reference["history"],candidate["history"]):
        for key in ("iteration","lambda_exact","a5_exact","lambda_width","a5_width"):
            assert old[key]==new[key], (key,new["iteration"])


def suite(out):
    out.mkdir(parents=True,exist_ok=False)
    names = ("state8_fourier_interval.py","state8_fourier_refinement.py","state8_fixed_walls.py",
             "run_state8_fixed_walls.py","run_state8_fourier_refinement.py","state8_fixed_walls_protocol.txt")
    hashes = {key:hashlib.sha256((ROOT/key).read_bytes()).hexdigest() for key in names}
    old = ROOT/"results_state8_crossed_grid"
    historical = json.loads((old/"environment.json").read_text())
    assert all(hashes[k]==historical["source_sha256"][k] for k in names[:2])
    save(out/"environment.json",dict(arch=platform.machine(),os=platform.system(),release=platform.release(),
         python=platform.python_version(),python_flint=flint.__version__,flint=flint.__FLINT_VERSION__,
         workers=1,blocks=BLOCKS,source_sha256=hashes))
    archived = json.loads((old/"D_n22_m52_r1.json").read_text())
    legacy = measure(out,"frozen_square",22,"direct",legacy=True)
    direct = measure(out,"generalized_square_direct",22,"direct")
    check_direct(archived,legacy)
    check_direct(legacy,direct)
    for block,order in enumerate(BLOCKS,1):
        for n in order:
            measure(out,f"n{n}_gram_r{block}",n,"gram")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    suite(parser.parse_args().output)
