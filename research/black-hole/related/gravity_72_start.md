> **Archive note.** This guide describes the separate full solver supplement. The repository contains [the report](gravity_72_log.txt), [reference tables and figures](results_gravity_72/) and figure generation scripts. The large solver archive mentioned below is outside this commit.

# Prime 5 at 72 intervals

The same narrow packet is evolved with two polynomial degrees in a reduced model of an AdS black-hole interior. The quantity of interest is the difference between two angular Hecke charges. A second experiment refines only the component carrying the initial slope at the wall. It asks which part of a numerical solution controls a small difference between grids.

Start with **gravity_72_log.txt** for the conclusions. The protocol files contain the comparison rules. In the project workspace the charts and tables are in **results_gravity_72**. In the supplement they are in **reference72**. The full inputs and solver are included. Keep the original archive inside the output directory. It supplies the immutable starting code, 48 and 60 controls and the earlier experiments.

## Check the package

Verify the adjacent checksum before extracting black-hole-prime5-72.zip in an empty directory. Use shasum -a 256 -c black-hole-prime5-72.sha256 on macOS or sha256sum -c black-hole-prime5-72.sha256 on Linux. Enter the extracted folder and use a clean Python 3.10 environment with assertions enabled. The original computation used macOS arm64 and a C++17 compiler named c++. No network services are needed once the dependencies are installed.

    python3.10 -m venv .venv
    . .venv/bin/activate
    python run_72.py verify
    python -m pip install -r requirements.txt
    python run_72.py review

## Choose a calculation

| Command after python run_72.py | What runs |
| --- | --- |
| verify | Hash all packed files without loading the numerical libraries. |
| review | Check the recorded arrays, projections, native readings, all transfer cases, local summaries and tests. Rebuild the charts. |
| integrate | Start with stored 60 and 72 fields. Recompute the 24 main and 12 higher-order native readings and 20 transfer and high-strip integrations. Repeat eight order-16 integrations with separate branch totals. Reuse the four local summaries. |
| repeat | Retain the historical controls. Solve all 14 new wave evolutions and both new characteristic resolutions at both exterior positions. Rerun integrations, explicit sums and scoring. |

Use one worker by default. With extra CPU and memory, for example, use **python run_72.py repeat --workers 2**. The local reference runs sequentially in this mode. Allow multiple hours, possibly more than a day on one worker. Keep several GB of free space for the large intermediate fields. Run one command at a time per work folder. A repeated command checks the saved job outputs before reusing them. For a genuinely new run start with a clean extraction. The compiler is needed for integrate and repeat.

The three numerical modes keep separate run directories. Each produces a small return ZIP, a SHA-256 file and a comparison table. The absolute replay tolerance is 1e−13. The table includes historical controls which are shared inputs. Filter to u12 and d18 for the new wave evolutions. Percentages in the scientific tests have their own denominators. A completely matching replay can reproduce a failed convergence test. Do not count review, integrate, a virtual machine on the original host, or a local clean extraction as a second physical machine.

## What is independent

The repeat mode reruns the 72 grids with the original 60 control fields supplied. The 60 fields and their split are stored under results_gravity_mixed. To rerun those as well, extract the nested black-hole-prime5-convergence.zip separately and follow its full workflow. The larger characteristic fields are regenerated in repeat. The review uses the signed, stored integrations and local summaries. It does not recompute the wave equation. Its timing files describe the original runs. In integrate the time for the supplied evolutions also comes from the original machine.

gravity_72_campaign.py verifies the original archive and adds u12 and d18 to the allowed split grids in a private copy. The finite evolution kernel is unchanged. gravity_72_local.py extends a list of accepted characteristic step counts in memory. The original integration rules, characteristic reference values and 72 protocol are fixed throughout. gravity_72_transfer.py contains the new merged and compressed-region quadrature. gravity_72_angle.py repeats the tangential comparison at higher orders. gravity_72_branches.py checks the six branches separately. gravity_72_location.py locates the projected change using two smooth partitions. gravity_72_paired.py compares the four transfer combinations on shared nodes. gravity_72_score.py checks and scores the saved data. gravity_72_verify_local.py and gravity_72_sums.py perform the additional direct sums in repeat.

Report the mode, architecture, compiler, local timing, any warnings, comparison.csv and every failed check. No result here supplies a rigorous error bound, a continuum limit or a test of an observed black hole.
