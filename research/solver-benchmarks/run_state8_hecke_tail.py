"""Time the adaptive tail and two frozen controls in balanced isolated runs."""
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
from run_state8_split_tail import ROOT, SOURCES as FROZEN

ORDERS=("FAS","ASF","SFA","SAF","AFS","FSA")


def suite(out):
    out.mkdir(parents=True,exist_ok=False)
    sources=(*FROZEN,"state8_hecke_tail.py")
    names=(*sources,Path(__file__).name,"run_state8_split_tail.py","run_state8_fourier_refinement.py",
           "state8_hecke_tail_protocol.txt")
    hashes={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in names}
    old=json.loads((ROOT/"results_state8_split_tail/environment.json").read_text())
    assert all(hashes[n]==old["source_sha256"][n] for n in FROZEN)
    save(out/"environment.json",dict(os=platform.system(),release=platform.release(),arch=platform.machine(),
         python=platform.python_version(),python_flint=flint.__version__,flint=flint.__FLINT_VERSION__,
         workers=1,orders=ORDERS,source_sha256=hashes))
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1")
    env.pop("PYTHONPATH",None)
    entry="import sys,runpy;sys.path.insert(0,'.');runpy.run_path('state8_hecke_tail.py',run_name='__main__')"
    failures=[]
    for block,order in enumerate(ORDERS,1):
        for slot,case in enumerate(order,1):
            label=f"{case}_r{block}"
            with TemporaryDirectory(prefix="hecke-tail-") as temp:
                for name in sources:
                    shutil.copyfile(ROOT/name,Path(temp)/name)
                start=perf_counter()
                p=subprocess.run([sys.executable,"-I","-B","-c",entry,case,"result.json"],
                                 cwd=temp,env=env,capture_output=True,text=True)
                wall=perf_counter()-start
                if p.returncode:
                    save(out/(label+"_failure.json"),dict(returncode=p.returncode,stderr=p.stderr,stdout=p.stdout,seconds=wall))
                    failures.append(label)
                    continue
                result=json.loads((Path(temp)/"result.json").read_text())
            result.update(block=block,slot=slot,process_wall_seconds=wall,startup_seconds=result.pop("monotonic_start")-start)
            save(out/(label+".json"),result)
            print(label,format(wall,".3f"),flush=True)
    if failures:
        raise ArithmeticError(f"Missing results for {failures}")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    suite(p.parse_args().output)
