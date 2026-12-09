"""Time the four state-eight grids at the same precision and iteration count."""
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
from run_state8_fourier_refinement import SOURCES, save

ROOT = Path(__file__).resolve().parent
CASES = {"A": (20, 48), "B": (20, 52), "C": (22, 48), "D": (22, 52)}
ORDERS = ("ABDC", "BCAD", "CDBA", "DACB")
ENTRY = ("import sys,runpy;sys.path.insert(0,'.');"
         "runpy.run_path('state8_fourier_refinement.py',run_name='__main__')")


def sweep(output):
    output.mkdir(parents=True, exist_ok=False)
    names = (*SOURCES, "run_state8_fourier_refinement.py", Path(__file__).name,
             "state8_crossed_grid_protocol.txt")
    hashes = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names}
    previous = json.loads((ROOT/"results_state8_fourier_refinement/environment.json").read_text())
    assert all(hashes[name] == previous["source_sha256"][name] for name in SOURCES)
    save(output/"environment.json", dict(system=platform.system(), release=platform.release(),
         arch=platform.machine(), python=platform.python_version(), python_flint=flint.__version__,
         flint=flint.__FLINT_VERSION__, workers=1, cases=CASES, orders=ORDERS, source_sha256=hashes))
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    failed = []
    for block, order in enumerate(ORDERS, 1):
        for position, case in enumerate(order, 1):
            n, m = CASES[case]
            label = f"{case}_n{n}_m{m}_r{block}"
            with TemporaryDirectory(prefix="state8-grid-") as tmp:
                work = Path(tmp)
                for name in SOURCES:
                    shutil.copyfile(ROOT/name, work/name)
                cmd = [sys.executable, "-I", "-B", "-c", ENTRY, str(n), str(m),
                       "384", "tight", "certificate.json"]
                start = perf_counter()
                process = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True)
                wall = perf_counter()-start
                if process.returncode:
                    save(output/(label+"_failure.json"), dict(returncode=process.returncode,
                         stderr=process.stderr, stdout=process.stdout, process_wall_seconds=wall))
                    failed.append(label)
                    continue
                record = json.loads((work/"certificate.json").read_text())
            startup = record.pop("monotonic_start")-start
            first = record["history"][record["first_joint_iteration"]-1]
            record.update(case=case, block=block, position=position, process_wall_seconds=wall,
                          startup_seconds=startup, first_joint_seconds=startup+first["seconds"])
            save(output/(label+".json"), record)
            print(label, format(wall, ".3f"), flush=True)
    if failed:
        raise RuntimeError(f"Uncertified runs: {failed}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    sweep(parser.parse_args().output)
