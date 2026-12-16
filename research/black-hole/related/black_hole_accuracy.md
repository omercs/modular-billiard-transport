# Which accuracy does the percentage measure?

16 December 2026. Check of the saved initial states, before the 40 retained coefficients are normalized again.

The entries are percentages of the initial positive norm in the chosen symmetry sector. They are obtained by summing the squared magnitudes of the first K overlaps in the ideal billiard basis. Both stored quadrature grids were checked. The figures below are rounded for readability.

| Initial shape packet | 8 modes | 20 modes | 40 modes |
|---|---:|---:|---:|
| Original B launch | 68.2838% | 99.1116% | 99.9635% |
| Narrow launch used for the 72-interval experiment | 62.8238% | 96.6790% | 99.9017% |

These numbers describe the representation of a chosen starting wave. They do not measure errors of detector readings, a percentage of particles tracked, or accuracy against observations. The black-hole wave concerns the relative stretching and shrinking of space. The [virtual astronaut experiment](../virtual-astronaut/astronaut_start.md) follows freely falling observers separately.

In an earlier, different kicked packet, 20 modes retained at least 99.6262% of the conserved weight but underestimated the initial current magnitude at height 1.75 by about 15.6%. See [packet weights](phase_packet_log.txt) and [two detectors](two_detector_log.txt).

At 51,200 time steps the two spatial methods for the narrow packet differed by 1.6174% of the fixed full prime-5 reference on s9. The 60-to-72 spatial change at fixed degree six and 25,600 steps was 2.5939%. These are sensitivity checks. See [the detailed convergence study](gravity_72_log.txt).

For physics and assumptions see [De Clerck, Hartnoll and Santos, section 5.1](https://arxiv.org/html/2312.11622v4#S5.SS1) and [our packet construction](black_hole_quantum_log.txt).

Input [overlaps.json](results_gravity_packet/overlaps.json) with SHA-256 d3cdb17228dc8a06aca42d862b27705affa68c9b861e7ccfd3b7ffe9ef887e24. The saved interval bounds depend on the spectral inputs described in the packet record.
