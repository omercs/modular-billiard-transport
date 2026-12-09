"""Build the deterministic cross-machine state-eight replay bundle."""
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent
STEM = "state8_benchmark_replay"
FILES = [
    "replay_state8_benchmark.py", "audit_state8_fourier_bounds.py",
    "state8_time_fourier.py", "state8_time_polynomial.py", "state8_fourier_interval.py",
    "state8_fourier_boundary_proof.txt", "state8_head_to_head_protocol.txt",
    "state8_head_to_head_fourier_settings.txt", "state8_head_to_head_log.txt",
    "state8_replay_check_instructions.txt", "state8_replay_error_audit.txt", "state_eight_replay.zip",
    "requirements.txt", "requirements-certification.txt",
    "reference_comparison/state8_widths.json","reference_comparison/SOURCE.txt",
    "results_state8_head_to_head/environment.json",
    "results_state8_head_to_head/fourier_primary.json",
    "results_state8_head_to_head/fourier_confirmation.json",
    "results_state8_head_to_head/polynomial.json",
]


def build():
    files = {name: (ROOT/name).read_bytes() for name in FILES}
    hashes = {k: hashlib.sha256(v).hexdigest() for k,v in sorted(files.items())}
    files["BENCHMARK_SHA256.json"] = (json.dumps(hashes,indent=2)+"\n").encode()
    target = ROOT / (STEM+".zip")
    with ZipFile(target.with_suffix(".tmp"),"w") as bundle:
        for name,data in sorted(files.items()):
            entry = ZipInfo(STEM+"/"+name,(2026,12,5,0,0,0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            entry.compress_type = ZIP_DEFLATED
            bundle.writestr(entry,data)
    target.with_suffix(".tmp").replace(target)
    checksum = hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix(".zip.sha256").write_text(checksum+"  "+target.name+"\n")
    print(checksum, target.name)


if __name__ == "__main__":
    build()
