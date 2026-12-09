"""Compare geometry-only 40, 60 and 80 mode height profiles with audited 40-mode data."""
import json
from pathlib import Path

import numpy as np

from plot_packet_scattering import STYLES, plt
from wall_transport import PACKETS, basis, cap_and_packet, nodes, shape, solve

OUT = Path(__file__).resolve().parent / "results_packet_scattering"
TIMES = np.arange(65) / 32
HEIGHTS = 1 + np.arange(65) / 32
CUTOFFS = (40, 60, 80)
GRIDS = {"control": (32, 116, 14), "fine": (36, 136, 13)}
POCKETS = {"away": (1.4375, 0.8125), "original": (1.53125, 1.125)}


def profiles(nx, nt, span, heights=HEIGHTS, times=TIMES):
    eigenvalues, vectors = solve(nx, nt, span, 0, modes=max(CUTOFFS))
    r = np.sqrt(eigenvalues - 0.25)
    _, packets = cap_and_packet(vectors, span, 0)
    z, weights = nodes(2 * nx + 18)
    _, jacobian, bottom, _ = shape(z, 0)
    horizontal, _ = basis(z, nx)
    expansion = (horizontal @ vectors.reshape(nx, -1)).reshape(len(z), nt, len(r))
    phases = np.exp(1j * r[:, None] * times)
    waves, norms = {}, {}
    for k in CUTOFFS:
        for name, coeff in packets.items():
            waves[k, name] = coeff[:k, None] * phases[:k]
            norms[k, name] = np.dot(r[:k], abs(coeff[:k]) ** 2)
    result = {key: np.empty((len(heights), len(times))) for key in waves}
    for i, y in enumerate(heights):
        vertical, _ = basis((y - bottom) / span, nt, True)
        # Basis represents phi/y. Integrating the density per log(y) supplies y dx.
        line = np.einsum("xt,xtn->xn", vertical, expansion)
        for (k, name), wave in waves.items():
            field = line[:, :k] @ wave
            velocity = line[:, :k] @ (r[:k, None] * wave)
            result[k, name][i] = (y * weights * jacobian) @ (field.conj() * velocity).real / norms[k, name]
    return result, r


def draw(fine, reference):
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    palette = LinearSegmentedColormap.from_list("density", ["#fcfbf7", "#e3e6cd", "#8ac2ae", "#42878f", "#264765", "#18213b"])
    palette.set_under("#b94670")
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.3), sharex=True, sharey=True, layout="constrained")
    delta_max = max(np.max(abs(fine[80, name] - reference[name])) for name in PACKETS)
    for j, (name, title, _) in enumerate(STYLES):
        ax, diff = axes[:, j]
        img = ax.pcolormesh(TIMES, HEIGHTS, fine[80, name], norm=Normalize(0, 5.5), cmap=palette, shading="nearest")
        change = diff.pcolormesh(TIMES, HEIGHTS, fine[80, name] - reference[name],
                                 cmap="PuOr_r", vmin=-delta_max, vmax=delta_max, shading="nearest")
        ax.set_title(title)
        diff.set_xlabel("Model time τ")
        for panel in (ax, diff):
            panel.set(xlim=(0, 2), ylim=(1, 3), xticks=[0, .5, 1, 1.5, 2])
            panel.axhline(1.75, lw=.7, ls="--", color="#475569")
            if name in POCKETS:
                y, t = POCKETS[name]
                panel.plot(t, y, marker="o", ms=8, mfc="none", mec="black", mew=1.0)
    axes[0, 0].set_ylabel("80 modes\nBilliard height y")
    axes[1, 0].set_ylabel("80 minus 40 modes\nBilliard height y")
    fig.colorbar(img, ax=list(axes[0]), extend="both", label="Charge per log height")
    fig.colorbar(change, ax=list(axes[1]), label="Change in density")
    fig.suptitle("Cusp excursions on the modular billiard", fontsize=16)
    fig.supxlabel("Circles mark the two earlier pockets. Magenta marks negative 80-mode samples. Full-spectrum signs there remain open.", fontsize=10)
    fig.savefig(OUT / "cusp_evolution_80.png", dpi=160)
    plt.close(fig)


def main():
    archived = json.loads((OUT / "height_profiles_40.json").read_text())
    assert archived["eigenmodes"] == 40
    from fractions import Fraction
    for key, grid in (("heights", HEIGHTS), ("times", TIMES)):
        np.testing.assert_array_equal([float(Fraction(v)) for v in archived[key]], grid)
    reference = {name: np.mean(np.asarray(a, float), axis=2) for name, a in archived["density_per_log_y"].items()}
    runs, frequencies = {}, {}
    for grid, settings in GRIDS.items():
        print("Solving", grid, settings, flush=True)
        # Accelerate can leave stale floating-point flags on return from BLAS.
        # Reject nonfinite outputs explicitly and compare with the interval map.
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            runs[grid], frequencies[grid] = profiles(*settings)
        assert np.isfinite(frequencies[grid]).all() and np.all(np.diff(frequencies[grid]) > 0)
    control, fine = runs["control"], runs["fine"]
    for result in runs.values():
        assert all(np.isfinite(a).all() for a in result.values())
    check40 = {name: float(np.max(abs(fine[40, name] - reference[name]))) for name in PACKETS}
    assert max(check40.values()) < 1e-4, check40
    output = dict(grids=GRIDS, cutoffs=CUTOFFS, max_abs_vs_archived_40=check40,
                  max_abs_r_grid_difference=float(np.max(abs(frequencies["control"] - frequencies["fine"]))),
                  diagnostics={}, targeted_pockets={}, map_comparison={})
    zero_heights = (HEIGHTS == 1) | (HEIGHTS >= 2)
    for k in CUTOFFS:
        output["diagnostics"][k] = {}
        for name in PACKETS:
            data = fine[k, name]
            other = control[k, name]
            output["diagnostics"][k][name] = dict(
                max_abs_initial_exact_zero=float(np.max(abs(data[zero_heights, 0]))),
                later_negative_samples=int(np.sum(data[:, 1:] < 0)),
                max_abs_grid_difference=float(np.max(abs(data - other))),
                later_grid_sign_disagreements=int(np.sum((data[:, 1:] < 0) != (other[:, 1:] < 0))))
    for name, (y, t) in POCKETS.items():
        i, j = list(HEIGHTS).index(y), list(TIMES).index(t)
        output["targeted_pockets"][name] = dict(y=y, time=t,
            values={grid: {k: float(data[k, name][i, j]) for k in CUTOFFS} for grid, data in runs.items()})
    for name in PACKETS:
        change = fine[80, name] - reference[name]
        output["map_comparison"][name] = dict(max_abs_80_minus_40=float(np.max(abs(change))),
                rms_80_minus_40=float(np.sqrt(np.mean(change**2))),
                pearson_80_to_40=float(np.corrcoef(reference[name].ravel(), fine[80, name].ravel())[0, 1]))
    np.savez_compressed(OUT / "cusp_resolution.npz", times=TIMES, heights=HEIGHTS,
                        **{f"{g}_{k}_{name}": a for g, data in runs.items() for (k, name), a in data.items()},
                        **{f"r_{g}": r for g, r in frequencies.items()})
    (OUT / "cusp_resolution.json").write_text(json.dumps(output, indent=2) + "\n")
    draw(fine, reference)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
