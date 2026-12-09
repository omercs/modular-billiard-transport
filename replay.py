"""Replay the five paper checks or prepare their original directory layout."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
CHECKS = (
    "packet_scattering.py",
    "packet_three_prime.py",
    "two_detector_balance.py",
    "wall_transport_bounds.py",
    "packet_binary_readout.py",
)


def prepare(destination):
    # Archived programs import one another by filename. Certificates also
    # record hashes under their original relative paths.
    entries = [ROOT / "requirements.txt"]
    for topic in sorted((ROOT / "research").iterdir()):
        if topic.is_dir():
            entries.extend(sorted(p for p in topic.iterdir()
                                  if p.suffix in (".txt", ".py") or p.name.startswith("results")))
    if len({p.name for p in entries}) != len(entries):
        raise ValueError("Two research entries share the same archived name")
    if destination.resolve().is_relative_to(ROOT / "research"):
        raise ValueError("Choose a replay directory outside the research inputs")
    destination.mkdir(parents=True, exist_ok=False)
    for source in entries:
        target = destination / source.name
        if source.is_dir():
            shutil.copytree(source, target)
        else:
            shutil.copy2(source, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", type=Path, metavar="NEW_DIRECTORY",
                        help="keep a working copy for individual scripts or regeneration")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare)
        print(f"Prepared {args.prepare.resolve()}")
        return
    with TemporaryDirectory(prefix="modular-billiard-") as parent:
        work = Path(parent) / "replay"
        prepare(work)
        for name in CHECKS:
            print(f"Checking {name}", flush=True)
            subprocess.run([sys.executable, name, "--check"], cwd=work, check=True)
    print("All five paper checks passed.")


if __name__ == "__main__":
    main()
