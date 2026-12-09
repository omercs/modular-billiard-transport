"""Time the declared blind Fourier configurations serially in isolated processes."""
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

ROOT = Path(__file__).resolve().parent
SOURCES = ("state8_fourier_interval.py","state8_fourier_refinement.py")


def save(path, data):
    path.write_text(json.dumps(data,indent=2)+"\n")


def suite(out):
    out.mkdir(parents=True,exist_ok=False)
    names = (*SOURCES,"state8_fourier_refinement_protocol.txt","run_state8_fourier_refinement.py")
    hashes = {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names}
    assert hashes[SOURCES[0]] == "8aa24ef36f17e1e0e5fb2923ad5f578c23f3578d03d4645a597e88a57e83297f"
    save(out/"environment.json",dict(system=platform.system(),release=platform.release(),
            architecture=platform.machine(),python=platform.python_version(),python_flint=flint.__version__,
            flint=flint.__FLINT_VERSION__,workers=1,source_sha256=hashes))
    env = os.environ.copy()
    env.pop("PYTHONPATH",None)
    env.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1")
    cases = [(0,"original"),(256,"original"),(0,"tight"),(256,"tight")]
    for modes,nodes,base,orders in [(20,48,384,[(0,1,2,3),(3,2,1,0),(2,0,3,1)]),
                                   (22,52,416,[(1,2,3,0)])]:
        for index,order in enumerate(orders,1):
            for case in order:
                extra,budget = cases[case]
                bits = base+extra
                label = f"n{modes}_{bits}_{budget}_r{index}"
                with TemporaryDirectory(prefix="state8-width-") as tmp:
                    work = Path(tmp)
                    for name in SOURCES:
                        shutil.copyfile(ROOT/name,work/name)
                    entry = "import sys,runpy;sys.path.insert(0,'.');runpy.run_path('state8_fourier_refinement.py',run_name='__main__')"
                    args = [sys.executable,"-I","-B","-c",entry,str(modes),str(nodes),str(bits),budget,"certificate.json"]
                    start = perf_counter()
                    subprocess.run(args,cwd=work,env=env,check=True)
                    wall = perf_counter()-start
                    data = json.loads((work/"certificate.json").read_text())
                startup = data.pop("monotonic_start")-start
                first = data["history"][data["first_joint_iteration"]-1]
                data.update(process_wall_seconds=wall,startup_seconds=startup,
                            first_joint_seconds=startup+first["seconds"],repeat=index)
                save(out/(label+".json"),data)
                print(label,format(wall,".3f"),flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    suite(parser.parse_args().output)
