"""Build the Pages player from the frozen, offline flight and check its download."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
import argparse
import json

DEST = Path(__file__).resolve().parent
SOURCE = DEST.parents[1] / "research/black-hole/virtual-astronaut"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the tracked player without writing files.")
    args = parser.parse_args()
    archive = DEST / "virtual-astronaut.zip"
    digest = (DEST / "virtual-astronaut.zip.sha256").read_text().split()[0]
    if sha256(archive.read_bytes()).hexdigest() != digest:
        raise ValueError("The download does not match its checksum")
    manifest = "astronaut_sha256.json"
    entries = json.loads((SOURCE / manifest).read_bytes())
    with ZipFile(archive) as bundle:
        names = [*entries, manifest]
        if sorted(bundle.namelist()) != sorted("virtual-astronaut/" + k for k in names):
            raise ValueError("Unexpected download contents")
        for name in names:
            data = (SOURCE / name).read_bytes()
            if name in entries and sha256(data).hexdigest() != entries[name]:
                raise ValueError(name)
            if bundle.read("virtual-astronaut/" + name) != data:
                raise ValueError("Download differs from " + name)

    results = SOURCE / "results_astronaut"
    html = (results / "flight.html").read_text()
    if html.count("../astronaut_log.txt") != 1 or html.count("<main>") != 1:
        raise ValueError("Update the companion links for the new flight template")
    html = html.replace("../astronaut_log.txt", "astronaut_log.txt")
    html = html.replace("<main>", """<main>
<nav aria-label="Flight resources" style="display:flex;flex-wrap:wrap;gap:6px 18px;margin-bottom:18px;font-size:14px">
  <a href="../index.html" style="color:#6addcb">← Back to the billiard</a>
  <a href="astronaut_log.txt" style="color:#adc1ce">Flight report</a>
  <a href="virtual-astronaut.zip" download style="color:#adc1ce">Download offline experiment</a>
  <a href="virtual-astronaut.zip.sha256" style="color:#adc1ce">SHA-256</a>
</nav>""")
    pages = {"index.html": html.encode(), "flight.png": (results / "flight.png").read_bytes(),
             "landmarks.csv": (results / "landmarks.csv").read_bytes(),
             "astronaut_log.txt": (SOURCE / "astronaut_log.txt").read_bytes().rstrip() + b"\n"}
    for name, content in pages.items():
        if args.check:
            if content != (DEST / name).read_bytes():
                raise ValueError("Out of date " + name)
        else:
            (DEST / name).write_bytes(content)
    print("Flight files and archive verified.")


if __name__ == "__main__":
    main()
