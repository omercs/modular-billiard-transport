# Hecke Symmetry and Certified Cusp Transport in a Quantum Cosmological Billiard

Reproducible verification scripts, interval-arithmetic certificates, and interactive web companion for the working paper:

> **Hecke symmetry and certified cusp transport in a quantum cosmological billiard**  
> Preprint: `paper/transport.tex` · Interactive Companion: `docs/index.html` (GitHub Pages) · Archive DOI: `10.5281/zenodo.XXXXXXX`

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