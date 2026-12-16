# A photon and seven falling particles

[Open the flight](https://omercs.github.io/modular-billiard-transport/astronaut/) · [Offline download](../../docs/astronaut/virtual-astronaut.zip) · [Full report](virtual-astronaut/astronaut_log.txt) · [Reproduce the run](virtual-astronaut/astronaut_start.md) · [Next experiments](virtual-astronaut/astronaut_plan.txt)

An observer falling at 60% of the speed of light sends a flash inward. Six other particles surround the observer in three opposite pairs. Imagine measuring the distance between each pair as they fall. Which pairs move closer together? Does the answer change at the horizon?

Press **Play**, then **Light crosses** and **Observer crosses**. Switch to the vacuum control. The player keeps the observer at the same depth so you can compare the radial tide. For local use, open [flight.html](virtual-astronaut/results_astronaut/flight.html) in a browser after cloning or extracting the download.

![Observer time, received frequency, radial tides and remaining volume in two planar geometries](virtual-astronaut/results_astronaut/flight.png)

## How to read the measurements

We used a planar anti-de Sitter black hole with three vector fields, following [De Clerck, Hartnoll and Santos](https://arxiv.org/abs/2312.11622). Model P uses our own field strengths and positive squared vector mass. The vacuum control removes those fields. Both launches start at area depth 0.8. The horizon is at 1. We chose 2 as a finite stopping point for the group.

| Measurement | Model P | Vacuum control |
|---|---:|---:|
| Observer time at the horizon | 0.3313 | 0.2857 |
| Light frequency at the horizon, relative to emission | 80.00% | 80.00% |
| Observer time at depth 2 | 0.7680 | 0.6483 |
| Radial acceleration per unit separation at depth 2 | −6.273 | +7.000 |
| Volume remaining at depth 2 | 31.65% | 49.33% |

The clock measures proper time in units of the AdS radius divided by the speed of light. A succession of falling receivers measures the frequency of the same ray. The emitter cannot catch its flash. At depth 2 the group in model P is being squeezed in all three directions. The vacuum control has a stretching radial tide. The group's size depends on the history of the fall.

The [landmarks](virtual-astronaut/results_astronaut/landmarks.csv) include two additional observer speeds. The [direct trajectories](virtual-astronaut/results_astronaut/cloud.csv) check the [tidal calculation](virtual-astronaut/results_astronaut/lengths.csv) in model P. The largest discrepancy was below two billionths of the initial separation. These tests measure numerical agreement in an idealized geometry. They give no observational accuracy percentage for real black holes.

## Where the prime numbers enter

The billiard wave describes the shape of space. The astronaut follows a path through one fixed spacetime. We recovered the same three field strengths that set the walls in the earlier quantum experiment. The [archived Hecke measurements](virtual-astronaut/results_astronaut/hecke_archive.csv) refer to that wave. Prime labels never enter the particle equations. The [combined table](virtual-astronaut/results_astronaut/independence.csv) pairs existing wave measurements with different launches to show this independence.

Only the clock calculation continues to the much deeper slices used in the wave study. Read the [clock report](virtual-astronaut/astronaut_log.txt) before interpreting the [logarithmic increments](virtual-astronaut/results_astronaut/interior.csv). The model gives no continuation through the singularity.

## Related work

These numerical studies are separate from the certified enclosures in the working paper.

| Question | Report | Figures and data |
|---|---|---|
| How well does the billiard predict a changing spatial geometry? | [Earlier interior comparison](related/black_hole_log.txt) | [Interior track](related/results_black_hole/interior_track.png) · [Recorded comparisons](related/results_black_hole/) |
| What changes when two waves have the same prime statistics? | [Packet construction and phase reversal](related/black_hole_quantum_log.txt) | [Phase reversal](related/results_gravity_packet/phase_switch.png) · [Prime directions](related/results_gravity_packet/prime_directions.png) |
| How do the Hecke readings change across models? | [Transfer study](related/gravity_transfer_log.txt) | [Depth comparison](related/results_gravity_transfer/transfer.png) · [Measurements](virtual-astronaut/results_gravity_transfer/measurements.csv) · [Frozen inputs](virtual-astronaut/results_gravity_transfer/) |
| How stable is the narrow prime-5 calculation? | [72-interval report](related/gravity_72_log.txt) · [What the percentages measure](related/black_hole_accuracy.md) | [Grid comparison](related/results_gravity_72/resolution.png) · [Along the wall](related/results_gravity_72/tangential.png) · [Tables and figures](related/results_gravity_72/) |

At 51,200 steps the two prime-5 spatial methods differed by 1.62% of the reference. Changing the degree-six grid from 60 to 72 intervals at 25,600 steps still shifted the result by 2.59%. Full numerical convergence and an independent computer replay remain open.

## Reproducibility

With the [repository dependencies](../../requirements.txt) installed, run these commands from the repository root.

```sh
python3 docs/astronaut/build.py --check
python3 research/black-hole/virtual-astronaut/replay_astronaut.py
```

The first command checks the companion page, the offline ZIP and its [checksum](../../docs/astronaut/virtual-astronaut.zip.sha256). The second runs the flight from frozen inputs in a fresh temporary directory. See the [local replay record](replay-check.txt). Node.js enables an optional test of the player controls.

The related studies include selected reports, figures and recorded tables. Their original reports also reference separate solver archives and working directories. The flight replay imports the saved wave data. It does not rerun those earlier solvers. To regenerate the four prime-5 figures from the saved tables, run `gravity_72_plot.py` and `gravity_72_angles_plot.py` in [related](related/).
