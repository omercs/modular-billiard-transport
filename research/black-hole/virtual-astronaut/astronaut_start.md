# Virtual astronaut replay

Open [flight.html](results_astronaut/flight.html) locally and press **Play**.
The simulation starts with the end measurements on screen. **Launch** resets
the view. Change the geometry to compare tides at the same astronaut depth.
The [flight report](astronaut_log.txt) contains definitions, assumptions,
derivations, sources and numerical checks. See [the plan](astronaut_plan.txt).

## Reproduce the results

Use Python 3.10 or newer with NumPy, SciPy and Matplotlib. The recorded run
used Python 3.10.16, NumPy 2.2.6, SciPy 1.15.3 and Matplotlib 3.10.7.
From the extracted virtual-astronaut directory, run the following command.

    python3 replay_astronaut.py

The replay verifies SHA-256 for the bundled sources and frozen inputs, builds
in a new temporary directory, compares the numeric outputs with the supplied
tables, and leaves those tables untouched. The optional user-interface
test runs when Node.js is available. It requires no additional libraries.
The replay reports the path of the new results. Compare numerical values
across platforms. PNG bytes and machine metadata may vary.

To recreate files in place, use these commands in order. These replace
the local results, so use a copy if you want to preserve the reference.

    python3 astronaut.py
    python3 astronaut_interior.py
    python3 astronaut_figures.py
    node astronaut_ui_test.js

The first stage evolves the probes and checks the analytic control.
The second integrates a continuation of the clocks and compares frozen
Hecke data. The third renders the figure and the offline player.
The fourth is an optional control test. All stages work offline when
dependencies are installed. A full replay takes seconds to minutes.

The inputs come from the previous P shooting and quantum transfer runs.
This package tests the flight given those inputs. It does not refit the
boundary sources, reproduce the original wave solver or certify its errors.
For comparison with another computer, retain the output, Python and package
versions, machine description and the replay report. The ZIP checksum is
stored beside the ZIP in the project output directory.

