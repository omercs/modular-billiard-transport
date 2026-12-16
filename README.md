# Hecke Symmetry and Certified Cusp Transport in a Quantum Cosmological Billiard

[Working paper (PDF)](paper/transport.pdf) · [LaTeX source](paper/transport.tex) · [Interactive companion](https://omercs.github.io/modular-billiard-transport/) · [Release v1.0.0](https://github.com/omercs/modular-billiard-transport/releases/tag/v1.0.0) · [How to cite this work](#how-to-cite-this-work)

## How we got here from prime numbers

**What does the gap between 7 and 11 have to do with a vibrating drum?** Start by counting primes. A curious way of drawing that count leads to a winding curve, a pattern in quantum experiments, and a curved billiard table where the pattern changes.

[Virtual astronaut](#what-would-a-falling-observer-measure) · [Skip to the mathematics](#the-mathematics-behind-the-pictures) · [Explore the repository](#explore-the-repository) · [Replay the paper](#replay-the-paper)

### Step 1. Build a staircase out of smooth waves

Walk along the number line. Take one step up whenever you land on a prime, a whole number greater than 1 divisible only by 1 and itself. By 7 you've climbed four steps, one each for **2, 3, 5 and 7**. Walk past 8, 9 and 10 on the same landing. At 11, climb to the fifth step. Mathematicians write your height as $\pi(x)$, the number of primes up to and including $x$.

![The prime count rises at 2, 3, 5, 7, 11 and 13. A dotted trend and a rippling curve run through the steps, with five illustrative waves underneath.](docs/figures/prime-staircase.jpeg)

*Trace the long flat stretch from 7 to just before 11. How could smooth curves ever draw a corner that sharp?*

An **audio synthesizer** can build a buzzy, nearly square wave by adding smooth sine waves. Where several peaks line up, the signal rises steeply. Elsewhere, peaks and troughs cancel, leaving a nearly flat top. Add more of the right frequencies and the corners get sharper.

**Riemann’s explicit formula** does something similar for primes. The **dotted line** sketches the average climb, roughly $x/\ln x$ for large $x$. The **waves underneath** suggest the corrections. Each pair of zeta zeros contributes a ripple whose “pitch” comes from the height of the zero. With only a few ripples the steps look blurry. More of them reveal finer detail, with some overshoot near the jumps. [Watch the reconstruction one zero at a time](https://math.ucr.edu/home/baez/mathematical/riemann_explicit_formula/riemann_explicit_formula.html)

<details>
<summary>Why does the staircase stay flat at 9 if 9 is made entirely of threes?</summary>

Riemann first counted primes **and their powers**. A prime earns a whole step, its square earns half a step, its cube a third, and so on. That gives 9 a half-step because $9=3^2$. A correction removes those extra steps to recover the ordinary prime count. At a jump, the usual symmetric sum gives the midpoint. The staircase counts the new prime in full.

The five waves in the picture are sketches. The actual ripples keep time on a logarithmic scale, where the stretch from 2 to 4 gets as much room as the stretch from 4 to 8.

</details>

### Step 2. Find the pitches on the zeta spiral

Where does the synthesizer get its list of pitches? Every whole number above 1 breaks down into primes in just one way, apart from their order. For instance, $12=2\times2\times3$. Euler used this fact to pack information about all the primes into a single mathematical function, now called the **Riemann zeta function**.

Imagine a dial marked $t$ and a pen moving across a sheet of paper. The dial controls the **input**. The pen draws the **output**. Like a point on a map, that output has two coordinates, called its real and imaginary parts.

Keep the first part of the input fixed at ½ and turn the dial upward. The input follows a straight path called the **critical line**. The pen drawing the output $\zeta(1/2+it)$ traces loops.

![A sketch of the zeta output winding across a plane. The orange bullseye is the point where the real and imaginary parts both vanish.](docs/figures/riemann-zeta-spiral.jpeg)

*Imagine a lighthouse beam sweeping across a map. Each time its spot hits the orange bullseye, write down the dial reading. Both output coordinates are zero at that instant.*

The first four positive readings are about **14.135, 21.022, 25.011 and 30.425**. These are the pitches from Step 1. The second reading, for instance, sets the pace of a ripple in the prime count. On the flat page all four hits leave ink on the same spot. How do we see the distance between them? [Odlyzko’s table of zero heights](https://www-users.cse.umn.edu/~odlyzko/zeta_tables/zeros1)

#### Pull the spiral into 3D

[![At left the crossings overlap at the origin. At right a teal ribbon winds around a dark rod, with four orange dots marking different heights along it.](docs/figures/riemann-zeta-curve-3d.jpeg)](https://omercs.github.io/modular-billiard-transport/#zeta)

**Try it yourself.** Drag the curve to rotate it. Switch to **2D** to look down the rod, then move the slice from **0.50** to **0.60**. Pick one of the four heights and watch the gap open in the close-up. [Open the interactive zeta curve](https://omercs.github.io/modular-billiard-transport/#zeta)

Imagine drawing on a stack of transparent sheets, moving up one sheet with each tick of the dial. The pen leaves a **ribbon threaded by a skewer**. The two coordinates on each sheet still show the zeta output. The third coordinate records when the pen got there.

- **From the side**, the skewer runs through the bullseye of every sheet. Each orange dot marks a different height where the ribbon touches it.
- **Looking down the skewer**, the sheets line up. All the dots overlap and the ribbon flattens back into the 2D picture.

**What would disprove the Riemann hypothesis?** The orange dots line up automatically because the rod marks zero on every sheet. The real question is **which ribbons ever touch it**. Add a second dial that changes the fixed ½ in the input. Set it to 0.6 and draw a fresh ribbon. At the exact height of the first zero, this new ribbon misses the rod by about **0.0762**. That's one check at one height.

The hypothesis says that among all slices between 0 and 1, **only the ½ slice ever hits the rod**. A single hit on any other slice would disprove it. The drawings illustrate one slice, with simplified loops. The challenge is to account for every slice at every height. [Clay Mathematics Institute](https://www.claymath.org/millennium/riemann-hypothesis/) · [NIST on zeta zeros](https://dlmf.nist.gov/25.10)

<details>
<summary>What are the three coordinates, and how can I check the near-miss?</summary>

For an input $s=\sigma+it$, plot $(\mathrm{Re}\,\zeta(s),\,\mathrm{Im}\,\zeta(s),\,t)$. The rod consists of points $(0,0,t)$. The distance to it is the magnitude of the zeta output. The first positive zero has height $t_1\approx14.1347251417$. Using the project's Python dependencies, you can change the slice while keeping that height fixed.

```python
from flint import acb, arb, ctx

ctx.prec = 160
t1 = acb.zeta_zero(1).imag
for sigma in ("0.5", "0.6"):
    distance = abs(acb(arb(sigma), t1).zeta())
    print(sigma, distance)
```

Using the rounded dial reading 14.135 would also leave a tiny gap on the ½ slice. The code uses the more precise zero height.

</details>

### Step 3. Compare the gaps with a quantum experiment

Read the orange dots along the rod like rungs on a ladder. Subtract neighboring heights and the first three gaps are about **6.887, 3.989 and 5.414**. Now imagine a guitar string. Its length and the way its ends are fixed determine which vibrations fit. A trapped quantum particle also has a ladder of allowed energies. What happens if we measure the gaps on that ladder too?

Give each ladder its own ruler. Call the average gap in a small neighborhood **1**, so a gap of **0.2** is one fifth of that average. Now we can ask the same question of both ladders. **How often are two rungs unusually close?**

![Two ladders illustrate quantum energies and zeta-zero heights. At the left edge of the spacing graph the dashed Poisson curve is high and the teal GUE curve starts at zero.](docs/figures/spectral-repulsion.jpeg)

*Look at the left edge of the graph. The curves show how common very small gaps are. The two ladders illustrate a statistical comparison. Their rungs needn't match one by one.*

- **Dashed gray, like raindrops on a roof.** A drop can land an instant after the last one. With independent arrivals at a steady rate, short waits are common. This is the **Poisson** picture. The curve's height at zero is a density. The chance of an exact tie is still zero.
- **Teal, like strangers choosing seats on a long bench.** People tend to leave a little space. Very small gaps are rare. Physicists call this **level repulsion**. When two wave patterns with the same frequency mix, their combined vibrations can split into two distinct frequencies.

In a chaotic microwave cavity, researchers used a magnetized strip to break time-reversal symmetry. The gaps between resonances moved toward the teal pattern, called **GUE**. High zeta zeros show strikingly similar spacing statistics. In the sample below, just **83 of 9,999** gaps were smaller than one fifth of the mean. The Poisson model would predict about **1,813**. [Cavity experiment](https://anlage.umd.edu/AnlagePubs/SoPRL1995.pdf) · [The measured gaps](#how-can-you-compare-a-laboratory-spectrum-with-riemann-zeros)

<details>
<summary>How close is the match? What does “identical” mean in the picture?</summary>

The proposed match with GUE at ever greater heights is still a conjecture. Montgomery and Dyson's connection concerned correlations between pairs of zeros, including pairs with other zeros in between. The chart asks the related question about **next-door neighbors**. Its teal line sketches an approximation to the GUE prediction. [Odlyzko’s comparison of the two statistics](https://www-users.cse.umn.edu/~odlyzko/doc/arch/zeta.zero.spacing.pdf)

</details>

### Step 4. Listen to a curved billiard table

Picture a billiard table with two straight sides, a curved end and a long narrow opening called the *cusp*. Send a ball across it twice with slightly different starting directions. After several bounces the paths can be far apart. Now stretch a drumskin over the same shape and ask which standing waves fit.

The bouncing ray is chaotic, yet the gaps between this drum's levels look more like **raindrops**. Its geometry gives the waves extra symmetries, one for each prime. Each symmetry tests a wave by combining copies of it and seeing how much the pattern grows, shrinks or reverses sign. These are the **Hecke measurements** you can try in the chart. The spacing evidence comes from large published computations. Our eight waves give just seven gaps. [Published billiard spacing data, Figure 12](https://arxiv.org/html/2312.11622v4#S7.F12)

| Picture to remember | Everyday analogy | What to look for |
|---|---|---|
| Prime staircase | A synthesizer adding smooth tones | Ripples sharpen into steps at primes. |
| Zeta ribbon | Transparent sheets on a skewer | The same bullseye gets hit at different heights. |
| GUE gaps | Strangers leaving room on a bench | Very close neighbors are rare. |
| Poisson gaps | Raindrops arriving independently | Short gaps are common, as in the large modular billiard studies. |

[![Illustration of the modular billiard with orange orbit loops winding around a cusp, red and blue standing-wave lobes, and insets for primes and the spectrum.](docs/figures/arithmetic-chaos.jpeg)](https://omercs.github.io/modular-billiard-transport/#chaos)

**Try a puzzle in the chart.** Can three signs tell two waves apart? Pause the ray and compare **modes 3 and 5**. Switch through primes **2, 3 and 5**. Both waves answer **−, +, −**. Now go back to prime 2 and read the numbers. One is about **−0.23** and the other about **−1.54**. The signs agree, but the wave shapes and the sizes of their responses differ. [Open the interactive chaos chart](https://omercs.github.io/modular-billiard-transport/#chaos)

That led us to a harder question. Mix standing waves into a moving packet. **If two packets give the same probabilities for every prime measurement, can they still travel in different directions?** In a model of the universe near a singularity, this same triangle describes how space stretches along different directions. We can put a detector across the triangle and watch the two packets separate. [Jump to the detector result](#if-the-prime-statistics-agree-what-can-a-detector-still-see)

## The mathematics behind the pictures

In the billiard illustration, the orange loops represent classical paths and the red and blue lobes show opposite signs of a standing wave. The GUE inset is a comparison curve. The label $\ln p$ belongs to the zeta formula. The length of a modular orbit comes from its matrix trace.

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

## What would a falling observer measure?

[Launch the virtual astronaut](https://omercs.github.io/modular-billiard-transport/astronaut/) · [Download the offline experiment](docs/astronaut/virtual-astronaut.zip) · [Read the flight report](research/black-hole/virtual-astronaut/astronaut_log.txt)

Imagine sending a flash of light ahead of you as you fall through a horizon. Six free particles surround you in three pairs. Watch the distances between them change. At the same interior depth, the group retains **31.65%** of its starting volume in the model with three vector fields and **49.33%** in the vacuum control. Switch between the two geometries to see the radial tide change sign.

[![Time, photon frequency, radial tides and group volume across the horizon](docs/astronaut/flight.png)](research/black-hole/)

This numerical experiment follows test particles in an idealized planar black hole. The same geometry supplies the fields for a separate quantum billiard calculation. The prime measurements belong to that wave. They exert no force on the particles in this model. [Explore the relationship and numerical checks](research/black-hole/)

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
| Follow light and free particles across a horizon | [Flight, Hecke comparison and replay](research/black-hole/) |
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
