# Hecke Symmetry and Certified Cusp Transport in a Quantum Cosmological Billiard

Reproducible verification scripts, interval-arithmetic certificates, and interactive web companion for the working paper:

> **Hecke symmetry and certified cusp transport in a quantum cosmological billiard**  
> [Working paper (LaTeX source)](paper/transport.tex) · [Interactive web companion](https://omercs.github.io/modular-billiard-transport/)

## How we got here from prime numbers

We started by exploring the Riemann zeta function, whose Euler product has one factor for each prime. We wanted to know whether we could recover numbers associated with the primes using only the shape of a billiard. We looked for standing waves, called *Maaß forms*, in a hyperbolic triangle known as the modular billiard. For each prime, a symmetry called a *Hecke operator* assigns a number to each standing wave. We reconstructed the first eight odd modes from the billiard and checked their numbers at 2, 3, and 5.

The same triangle appears in a model of gravity near a spacelike singularity. There, a point in the triangle describes how space stretches or shrinks along three directions. We combined standing waves into two packets with the same initial shape and opposite kicks. Every prime measurement gives the same probabilities for both packets. Their waves reinforce one another in different places because the kicks change their relative phases. By internal time $\tau=1/2$, the fractions of total signed charge above the detector at $y=1.75$ differ by **about 35 percentage points**.

To see the effect, open **Cusp Excursions & Conservation** in the web companion and compare the two kicks at $\tau=0.50$. The animation interpolates between selected values and uses illustrative error bars. For the certified lower and upper bounds at each of the 65 sampled times, use the [transport data](results_packet_scattering/comparison.json).

## Key Certified Results (All-Spectrum Enclosures)

| Experiment | Main Certified Outcome | Certificate File |
|---|---|---|
| **Cusp transport ($\tau = 1/2$, $y > 7/4$)** | Opposite kicks differ by **34.0913–37.2967 pp** of total charge ($\ge 17.0456$ pp error floor for any Hecke-law-only predictor) | `results_packet_scattering/comparison.json` |
| **Conserved prime means ($\langle T_2\rangle, \langle T_3\rangle, \langle T_5\rangle$)** | Kick shifts have certified signs **$(+, +, -)$**; opposite kicks agree identically at all times | `results_packet_scattering/three_prime_certificate.json` |
| **Two-detector conservation ($y = 3/2, 7/4$)** | All 60 finite-mode balance residuals contain zero (max $|\text{res}|/N \le 4.425 \times 10^{-13}$); cuspward strip return certified in $(1/8, 1/4)$ | `results_two_detector/comparison.json` |
| **Wall deformations ($\pm 1/512$, $\tau \in [32, 160]$)** | Raised minus lowered mean charge resolved positive for both kicked packets ($+0.0354$ to $+0.2028$ pp cuspward; $+0.0063$ to $+0.1737$ pp away) | `results_wall_transport/certificate.json` |
| **Ideal binary readouts & interferometer** | Hecke-sign bit-1 odds: $34.12\text{–}34.21\%$ (original), $43.02\text{–}43.10\%$ (either kick); two-mode 50/50 recombination at $\tau = 0.59515347$ | `results_packet_scattering/binary_readout.json` |

## Setup

Python 3.10+ and `python-flint 0.9.0` (Arb ball arithmetic) are required:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
