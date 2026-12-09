"""Replay the state-eight benchmark in a new directory; consult baselines after timing."""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
ARCHIVE_HASH = "0145960acd3acc9e474a60b929903f64948c1c1263adc3fec0863942b6d0a581"
HEIGHT = Path("results_eighth_height8")


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def machine():
    import flint
    import numpy
    import scipy

    libraries = {}
    for name, config in [("numpy", numpy.show_config(mode="dicts")), ("scipy", scipy.__config__.CONFIG)]:
        blas = config["Build Dependencies"]["blas"]
        libraries[name] = {k: blas.get(k) for k in ("name", "version", "openblas configuration")}
    model = platform.processor()
    if sys.platform == "darwin":
        probe = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                               capture_output=True, text=True)
        if probe.returncode == 0:
            model = probe.stdout.strip()
    elif Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    return dict(os=platform.system(), release=platform.release(), arch=platform.machine(),
                cpu=model, python=platform.python_version(), logical_cpus=os.cpu_count(),
                affinity_cpus=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                packages={pkg: version(pkg) for pkg in ["python-flint","numpy","scipy","mpmath","matplotlib"]},
                flint=flint.__FLINT_VERSION__, flint_threads=flint.ctx.threads, blas=libraries)


def run_poly(out, frozen):
    archive = ROOT / "state_eight_replay.zip"
    assert digest(archive) == ARCHIVE_HASH
    with tempfile.TemporaryDirectory(prefix="state8-poly-") as temp:
        with ZipFile(archive) as bundle:
            bundle.extractall(temp)
        work = Path(temp) / "state_eight_replay"
        for name, expected in read(work / "SHA256.json").items():
            assert digest(work / name) == expected
        height = work / HEIGHT
        candidate = height / "candidate_26x72.json"
        original_hash = digest(candidate)
        steps = []
        if not frozen:
            candidate.unlink()
            steps.append(("construct", ["eighth_height8_trial.py"], 8))
        for name in ["screen.json", "bands.json"]:
            (height / name).unlink()
        prime = height / "prime5"
        shutil.rmtree(prime)
        steps.extend([("spectral_and_bands", ["check_eighth_height8.py"], 8),
                      ("integrate", ["eighth_height8_hecke.py","--workers","16"], 1),
                      ("assemble", ["check_eighth_height8_hecke.py"], 1)])
        env = dict(os.environ, PYTHONNOUSERSITE="1", MPLCONFIGDIR=str(work / ".mpl"))
        env.pop("PYTHONPATH", None)
        times = {}
        with (out / "polynomial.log").open("w") as log:
            start = perf_counter()
            try:
                for key, args, threads in steps:
                    before = perf_counter()
                    for k in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS"]:
                        env[k] = str(threads)
                    subprocess.run([sys.executable,"-s","-B",*args], cwd=work, env=env,
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
                    times[key] = perf_counter() - before
                    if key == "spectral_and_bands":
                        lambda_time = perf_counter() - start
                elapsed = perf_counter() - start
            finally:
                for source in [candidate, height/"screen.json", height/"bands.json", prime/"certificate.json"]:
                    if source.exists():
                        shutil.copyfile(source, out / source.name)
                if prime.exists():
                    shutil.make_archive(str(out / "prime5_witness"), "zip", prime)
        screen = read(out / "screen.json")
        certificate = read(out / "certificate.json")
        assert screen["passed"] and digest(candidate) == screen["trial_hash"] == certificate["trial_hash"]
        assert len(certificate["tile_hashes"]) == 356
        save(out / "polynomial.json", dict(lambda_interval=screen["eigenvalue_interval"],
             a5_interval=certificate["coefficient_interval"], trial_hash=digest(candidate),
             trial_byte_match=digest(candidate)==original_hash, workers=16,
             tile_count=len(certificate["tile_hashes"]), stage_seconds=times,
             lambda_seconds=lambda_time, joint_seconds=elapsed, frozen_trial=frozen))


def run_fourier(out):
    # The original timing wrapper copies just the solver into an isolated process.
    import state8_time_fourier as timer
    timer.OUT = out
    timer.time_fourier("fourier_primary",20,48,384)
    timer.time_fourier("fourier_confirmation",22,52,416)


def compare(out):
    reference = read(ROOT / "reference_comparison/state8_widths.json")
    records = {}
    for method, suffix, times in [("polynomial","_interval",("lambda_seconds","joint_seconds")),
            ("fourier_primary","_exact",("lambda_process_seconds","process_wall_seconds")),
            ("fourier_confirmation","_exact",("lambda_process_seconds","process_wall_seconds"))]:
        if not (out / (method+".json")).is_file():
            continue
        trial = read(out / (method+".json"))
        original = read(ROOT / "results_state8_head_to_head" / (method+".json"))
        if method.startswith("fourier"):
            assert trial["source_sha256"] == original["source_sha256"] == digest(ROOT/"state8_fourier_interval.py")
        row = {"original_seconds": [original[k] for k in times], "replay_seconds":[trial[k] for k in times]}
        for k, ext, limit in [("lambda","lambda_8","8.701e-17"),("a5","a_5","8.91e-17")]:
            actual = list(map(Fraction, trial[k+suffix]))
            past = list(map(Fraction, original[k+suffix]))
            public = list(map(Fraction, reference[ext]["published_interval_exact"]))
            width = actual[1]-actual[0]
            row[k] = dict(exact=list(map(str,actual)), width=str(width), width_approx=float(width),
                          target=limit, target_met=0 < width <= Fraction(limit),
                          identical_to_original=actual==past,
                          overlaps_original=max(actual[0],past[0]) <= min(actual[1],past[1]),
                          contains_public=actual[0] <= public[0] <= public[1] <= actual[1])
        records[method] = row
    for k in ["lambda","a5"]:
        intervals = [list(map(Fraction,row[k]["exact"])) for row in records.values()]
        assert intervals and max(v[0] for v in intervals) <= min(v[1] for v in intervals)
    save(out/"comparison.json",records)
    for row in records.values():
        for k in ["lambda","a5"]:
            assert row[k]["target_met"] and row[k]["overlaps_original"] and row[k]["contains_public"], (k,row[k])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--frozen-trial",action="store_true",help="Additional verification-only timing, excluding trial construction")
    args = parser.parse_args()
    manifest = ROOT / "BENCHMARK_SHA256.json"
    if manifest.is_file():
        for name, expected in read(manifest).items():
            if digest(ROOT / name) != expected:
                raise ValueError(f"Changed benchmark input: {name}")
    out = args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    save(out/"environment.json",machine())
    run_fourier(out)
    try:
        run_poly(out,args.frozen_trial)
    finally:
        compare(out)


if __name__ == "__main__":
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise RuntimeError("Enable Python assertions in all processes")
    main()
