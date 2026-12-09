# Hecke Symmetry and Certified Cusp Transport in a Quantum Cosmological Billiard

Reproducible verification scripts, interval-arithmetic certificates, and interactive web companion for the working paper:

> **Hecke symmetry and certified cusp transport in a quantum cosmological billiard**  
> [Read the paper (PDF)](paper/transport.pdf) · [LaTeX source](paper/transport.tex) · [Interactive web companion](https://omercs.github.io/modular-billiard-transport/)

## How we got here from prime numbers

We started by exploring the Riemann zeta function, whose Euler product has one factor for each prime. We wanted to know whether we could recover numbers associated with the primes using only the shape of a billiard. We looked for standing waves, called *Maaß forms*, in a hyperbolic triangle known as the modular billiard. For each prime, a symmetry called a *Hecke operator* assigns a number to each standing wave. We reconstructed the first eight odd modes from the billiard and checked their numbers at 2, 3, and 5.

The same triangle appears in a model of gravity near a spacelike singularity. There, a point in the triangle describes how space stretches or shrinks along three directions. We combined standing waves into two packets with the same initial shape and opposite kicks. Every prime measurement gives the same probabilities for both packets. Their waves reinforce one another in different places because the kicks change their relative phases. By internal time $\tau=1/2$, the fractions of total signed charge above the detector at $y=1.75$ differ by **about 35 percentage points**.

To see the effect, open **Cusp Excursions & Conservation** in the web companion and compare the two kicks at $\tau=0.50$. The animation interpolates between selected values and uses illustrative error bars. For the certified lower and upper bounds at each of the 65 sampled times, use the [transport data](research/wavepackets/results_packet_scattering/comparison.json).

## Explore the repository

| What would you like to explore? | Where to start |
|---|---|
| Read the paper or rebuild its main figure | [Paper, figure and source](paper/) |
| Find standing waves and count the allowed states | [Spectral geometry](research/spectral-geometry/) |
| Recover the prime signatures of individual waves | [Hecke signatures](research/hecke-signatures/) |
| Compare the accuracy and cost of two solvers | [Solver benchmarks](research/solver-benchmarks/) |
| Follow prime coefficients into twisted L-functions | [L-function experiments](research/l-functions/) |
| Compare wavepackets, detector clicks and conserved charge | [Wavepacket transport](research/wavepackets/) |
| See what changes when a billiard wall moves | [Wall deformation](research/wall-deformation/) |
| Explore a hypothetical exit with an assumed crossing rule | [Exit model and saved comparisons](research/hypothetical-exit/) |

Each research folder keeps the scripts with their recorded results. Older file references can be looked up in the [original flat layout](https://github.com/omercs/modular-billiard-transport/tree/ddc0a35d79a596edd92eb4f94d3f252d40539955).

The hypothetical exit is a separate toy experiment. Its [saved comparison](research/hypothetical-exit/results_hypothetical_exit/comparison.json) is available to inspect. Replaying that extension also requires `hypothetical_exit_protocol.txt`, which is absent from the public archive. The five paper checks below use the inputs included here.

## Key Certified Results (All-Spectrum Enclosures)

| Experiment | Main Certified Outcome | Certificate File |
|---|---|---|
| **Cusp transport ($\tau = 1/2$, $y > 7/4$)** | Opposite kicks differ by **34.0913–37.2967 pp** of total charge ($\ge 17.0456$ pp error floor for any Hecke-law-only predictor) | [Transport intervals](research/wavepackets/results_packet_scattering/comparison.json) |
| **Conserved prime means ($\langle T_2\rangle, \langle T_3\rangle, \langle T_5\rangle$)** | Kick shifts have certified signs **$(+, +, -)$**; opposite kicks agree identically at all times | [Prime means](research/wavepackets/results_packet_scattering/three_prime_certificate.json) |
| **Two-detector conservation ($y = 3/2, 7/4$)** | All 60 finite-mode balance residuals contain zero (max $\lvert\text{res}\rvert/N \le 4.425 \times 10^{-13}$); cuspward strip return certified in $(1/8, 1/4)$ | [Strip balance](research/wavepackets/results_two_detector/comparison.json) |
| **Wall deformations ($\pm 1/512$, $\tau \in [32, 160]$)** | Raised minus lowered mean charge resolved positive for both kicked packets ($+0.0354$ to $+0.2028$ pp cuspward; $+0.0063$ to $+0.1737$ pp away) | [Wall comparison](research/wall-deformation/results_wall_transport/certificate.json) |
| **Ideal binary readouts & interferometer** | Hecke-sign bit-1 odds: $34.12\text{–}34.21\%$ (original), $43.02\text{–}43.10\%$ (either kick); two-mode 50/50 recombination at $\tau = 0.59515347$ | [Detector probabilities](research/wavepackets/results_packet_scattering/binary_readout.json) |

## Replay the paper

From the repository root, use Python 3.10 or later to install the dependencies and run the five checks.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python replay.py
```

The runner copies the archived inputs to a temporary directory, restores the relative paths recorded in the certificates, and compares the recalculated results with the saved intervals. To run an individual command printed in the paper, prepare a working directory first. For example,

```bash
python replay.py --prepare .replay
cd .replay
python packet_scattering.py --check
```

The prepared copy stays on disk for further experiments. Choose a new directory each time you prepare a fresh copy.
