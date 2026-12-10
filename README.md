# Hecke Symmetry and Certified Cusp Transport in a Quantum Cosmological Billiard

Reproducible verification scripts, interval-arithmetic certificates, and interactive web companion for the working paper:

> **Hecke symmetry and certified cusp transport in a quantum cosmological billiard**  
> [Read the paper (PDF)](paper/transport.pdf) · [LaTeX source](paper/transport.tex) · [Interactive web companion](https://omercs.github.io/modular-billiard-transport/)

[Release v1.0.0](https://github.com/omercs/modular-billiard-transport/releases/tag/v1.0.0) · [How to cite this work](#how-to-cite-this-work)

## How we got here from prime numbers

**If two waves give exactly the same answer to every prime-number measurement, can they still travel in different directions?** We came to that question by way of the Riemann zeta function, a bouncing ray, and a triangle that also appears in cosmology.

[![Illustration of the modular billiard with orange orbit loops winding around a cusp, red and blue standing-wave lobes, and insets for primes and the spectrum.](docs/figures/arithmetic-chaos.jpeg)](https://omercs.github.io/modular-billiard-transport/#chaos)

[Open the interactive chaos chart](https://omercs.github.io/modular-billiard-transport/#chaos) to follow a bouncing ray and choose a prime **2, 3 or 5**. Compare the signs across all eight odd standing waves, then select a wave to see its certified Hecke interval.

*Follow an orange loop to picture a classical ray returning to its starting point. The red and blue lobes depict the signed amplitude of a standing wave. The log p label comes from the zeta formula. A modular orbit gets its length from its matrix trace. The GUE inset is a comparison curve. Numerical studies of the odd modular billiard find Poisson-like spacings, and the prime-2 value is measured on each individual wave.*

### What do primes have to do with a bouncing ray?

Start with $2,3,5,7,\ldots$. Every positive integer has a unique factorization into primes. That is why Euler could write the Riemann zeta function as a product with one factor for each prime,

$$
\zeta(s)=\prod_p(1-p^{-s})^{-1},\qquad \mathrm{Re}(s)>1.
$$

There is a hint of waves in this formula. At $s=\sigma+it$, the factor $p^{-s}$ carries the phase $e^{-it\log p}$. As $t$ varies, each prime oscillates at its own rate. [NIST Digital Library of Mathematical Functions](https://dlmf.nist.gov/27.4)

Now launch a ray in the **modular billiard**, a triangle in the hyperbolic plane with a narrow end called the *cusp*. The ray follows the straightest path available in curved geometry and reflects off the walls. Nearby launch directions can lead to very different paths. Some rays return to their starting point and direction. On the unfolded modular surface, a closed path that is not a repetition of a shorter one is called a *primitive closed geodesic*. These paths play the role of primes in Selberg’s trace formula, which connects orbit lengths to the spectrum of standing waves.

The two kinds of “length” have different formulas. On the zeta side, the oscillation rate associated with $p^k$ is $k\log p$. On the modular surface, a hyperbolic integer matrix $M$ gives a closed geodesic of length $2\mathrm{arcosh}(|\mathrm{tr} M|/2)$. For instance, a matrix of determinant one and trace three gives a loop of length about **1.925**. Many distinct loops can have the same length, an important feature of this arithmetic geometry. [Ginzburg and Rudnick on the length spectrum](https://www.math.tau.ac.il/~rudnick/papers/ginzburg-rudnick.pdf)

### Where does the prime 2 show up in a wave?

Imagine tapping a drum shaped like the triangle. A classical ray traces one path. A standing wave fills the triangle. Color its positive lobes red and its negative lobes blue, and the boundaries between colors trace the nodes where the wave vanishes. In the odd sector the amplitude vanishes on all three walls. The standing waves are **Maaß cusp forms**. Solving $-\Delta\phi_n=\lambda_n\phi_n$ gives a ladder of allowed levels $\lambda_n$.

Each wave answers a second question. At a point $z$, take its values at $2z$, $z/2$ and $(z+1)/2$, add them, and divide by $\sqrt{2}$. This is the normalized **Hecke operator** $T_2$. For a simultaneous eigenstate the result is the original wave multiplied everywhere by a single number, $a_2$. Primes 3, 5 and higher give further checks on the same wave.

We reconstructed the first eight odd modes from the geometry without supplying known levels or prime coefficients to the construction. For **state eight**, the certified intervals give $\lambda_8\approx404.529171057377$ and $a_2\approx+0.85884761923$. The first number locates a rung on the ladder. The second describes the wave on that rung. Measuring the gaps between rungs discards the wave information used to recover $a_2$. [Eight-state certificate](research/spectral-geometry/results_eighth_height8/prime5/eight_state_summary.json)

Keep **mode 8** selected and switch primes. At 3, the Hecke operator returns about **+0.18728** times the wave. At 5, the factor is about **−1.39555**, so the transformed wave reverses sign. The chart keeps the original wave in view as you change the measurement. All 24 intervals exclude zero, so each sign follows directly from its bounds.

### How can you compare a laboratory spectrum with Riemann zeros?

![Four illustrated panels show two level ladders, rescaling by the mean gap, binning adjacent spacings, and comparing GUE and Poisson curves.](docs/figures/level-spacing-guide.jpeg)

*Read the two ladders separately. Unfold each sequence using its own local mean spacing, then look at the left edge of its histogram. The cyan GUE curve makes very small gaps rare. The dashed Poisson curve allows more of them. The bars here are illustrative. The histogram below uses 9,999 published zeta-zero gaps.*

1. **Collect one ordered sequence at a time.** In a microwave experiment, researchers swept the frequency of a chaotic cavity and recorded its resonances. Magnetizing a ferrite strip broke time-reversal symmetry and moved the spacing statistics toward the Gaussian unitary ensemble (**GUE**). For zeta, the comparable list consists of the computed heights $\gamma_n$ of zeros. A common statistical pattern lets us compare these two lists even though their individual entries have different meanings. [So, Anlage, Ott and Oerter’s cavity experiment](https://anlage.umd.edu/AnlagePubs/SoPRL1995.pdf) · [Odlyzko’s zeta-zero study](https://www-users.cse.umn.edu/~odlyzko/doc/arch/zeta.zero.spacing.pdf)
2. **Unfold the ladder.** A raw gap of one unit means something different in a sparse part of a spectrum than in a crowded part. If $\bar N(E)$ is the smooth count of levels up to $E$, the unfolded gap is $s_n=\bar N(E_{n+1})-\bar N(E_n)$. Within a narrow window of nearly constant density, use $s_n\approx(E_{n+1}-E_n)/\bar\Delta$, where $\bar\Delta$ is the local mean gap. For high zeta zeros the smooth density is approximately $\log(\gamma/2\pi)/(2\pi)$. In a billiard, use its own smooth counting law and compare levels of the same parity. [Unfolding the billiard spectrum, §7.2](https://arxiv.org/html/2312.11622v4#S7.SS2)
3. **Count the gaps.** Put the unfolded gaps into bins and divide each count by the number of gaps and the bin width. The area of a bar now gives the fraction in that bin. In the zeta window below, the mean raw gap is about 0.25675. The first gap is 0.51484, so it lands near $s=2$, about twice the usual spacing. [Odlyzko’s 10,000 tabulated zeros near index one trillion](https://www-users.cse.umn.edu/~odlyzko/zeta_tables/zeros3)
4. **Read the left edge of the histogram.** The usual GUE comparison curve is the *Wigner surmise*, an approximation to the large-matrix spacing density. It rises quadratically from zero. The Poisson curve starts at one, so it allows many more very small gaps. These are probability **densities**. Both continuous laws assign zero probability to an exact tie.

$$
P_{\mathrm{GUE\ surmise}}(s)=\frac{32}{\pi^2}s^2e^{-4s^2/\pi},
\qquad P_{\mathrm{Poisson}}(s)=e^{-s},\qquad s\ge 0.
$$

![Left: the eight certified odd billiard levels. Right: a histogram of 9,999 consecutive high zeta-zero gaps, with GUE and Poisson reference curves.](docs/figures/spectral_story.png)

**How rare is a close pair?** Of the 9,999 zeta gaps plotted here, **83 (0.83%)** were smaller than one fifth of the mean. Integrating the curves up to $s=0.2$ predicts **0.84%** for the GUE surmise and **18.13%** for Poisson. This is one finite comparison. GUE statistics for high zeta zeros remain conjectural. [Figure code and data source](docs/figures/make_spectral_story.py) · [Odlyzko’s analysis](https://www-users.cse.umn.edu/~odlyzko/doc/arch/zeta.zero.spacing.pdf)

### Why can a chaotic billiard have Poisson-like spacings?

Classical chaos describes how nearby rays separate. Level repulsion describes how often neighboring wave frequencies lie close together. In an ordinary chaotic, time-reversal-invariant spinless system, nearby levels of the same symmetry typically repel, with a spacing density that rises linearly near zero (**GOE**, the Gaussian orthogonal ensemble). Breaking time reversal can produce the quadratic GUE pattern seen in the magnetized cavity.

A simple picture explains repulsion. If two otherwise equal levels can mix with coupling $V$, their two new energies split by $2|V|$. An exact symmetry can forbid mixing. How often two levels nearly coincide across an entire spectrum is a statistical question.

The modular triangle has extra structure. Its integer geometry gives repeated orbit lengths, and a whole family of Hecke operators commutes with the wave operator. Large numerical studies of its odd spectrum find nearest-neighbor spacings consistent with Poisson. The project's eight certified levels supply just **seven gaps**. They let us verify individual waves and their prime signatures. The high-energy spacing comparison comes from much larger spectra. [Published modular spacing histograms, Figure 12](https://arxiv.org/html/2312.11622v4#S7.F12)

<details>
<summary>What about electrons, atomic nuclei, or a slightly different wall?</summary>

An electron confined to a chaotic quantum dot gives another setting where a magnetic field can break time-reversal symmetry. In compound nuclei, resonances with fixed spin and parity are commonly compared with the time-reversal-invariant GOE benchmark. The symmetry of the experiment determines which comparison makes sense. [Alhassid on quantum dots](https://doi.org/10.1103/RevModPhys.72.895) · [Mitchell, Richter and Weidenmüller on nuclear resonances](https://doi.org/10.1103/RevModPhys.82.2845)

A spacing histogram forgets the absolute levels and the shapes of the waves. Agreement with GUE leaves open the question of a physical Hamiltonian whose individual levels would be the Riemann zero heights. [Odlyzko on the spectral analogy](https://www-users.cse.umn.edu/~odlyzko/doc/arch/zeta.zero.spacing.pdf)

Moving a wall gives a different experiment. We displaced one wall by up to $1/512$ and measured long-time charge transport. To test for a change in spacing law, one would need a long sequence of levels for the deformed billiard, unfolded with its own smooth density. [Wall-deformation certificate](research/wall-deformation/results_wall_transport/certificate.json)

</details>

### If the prime statistics agree, what can a detector still see?

In a near-singularity model of gravity, a point in this same triangle describes how space stretches or shrinks along three directions at one spatial point. The detector at $y=1.75$ selects a range of those shapes. Give two wavepackets the same initial shape and opposite kicks. Each prime measurement sees exactly the same probabilities for both packets. Reversing the kick changes the **relative phases**, so their waves reinforce one another in different places.

At internal time $\tau=1/2$, the fraction of total signed charge above the detector is **38.89–41.17%** for the cuspward kick and **3.86–4.81%** for the opposite kick. Using the unrounded bounds, the difference is **34.0913–37.2967 percentage points**, including the contribution of higher modes. To see it, open *Cusp Excursions & Conservation* and select $\tau=0.50$. The animation interpolates between selected values and uses illustrative error bars. The data file gives the certified bounds at all 65 sampled times. [Interactive companion](https://omercs.github.io/modular-billiard-transport/) · [Transport certificate](research/wavepackets/results_packet_scattering/comparison.json)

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

## How to cite this work

Cansizoglu, O. (2026). *Hecke symmetry and certified cusp transport in a quantum cosmological billiard* (Version 1.0.0) [Research software and numerical certificates]. GitHub. [Versioned release](https://github.com/omercs/modular-billiard-transport/releases/tag/v1.0.0) · [BibTeX](CITATION.bib) · [Citation metadata](CITATION.cff)

[Omer Cansizoglu](https://github.com/omercs) directed the research and selected the experiments. [OpenAI Codex](https://openai.com/codex/) assisted with implementation, numerical checks, visualization and documentation. [ChatGPT](https://chatgpt.com/) assisted with exploratory research and explanations.
