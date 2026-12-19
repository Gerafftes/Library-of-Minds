"""Static R/S figures from the audited native observations."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm, TwoSlopeNorm
import numpy as np

GROUP_LABELS = {
    "untrained": "Untrained",
    "random_winner": "Random Search\nwinners",
    "evolution": "Evolution\nfinalists",
    "map_elites": "MAP-Elites",
    "frozen_core": "Trained\nFrozen Core",
    "full_training": "Full Training",
}
COLORS = ("#007d68", "#c5ccd3", "#a44631")


def save(fig, path):
    fig.savefig(path, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def neighborhood_plot(output, groups, summary, rows):
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10.8, 6.7), sharex=True, layout="constrained")
    fig.suptitle("Local fitness distributions by parent group", fontsize=16, fontweight="bold")
    values = [[r["delta_discovery_combined"] for r in rows if r["group"] == g] for g in groups]
    top.axhspan(-1e-4, 1e-4, color="#e1e9ed", alpha=0.45, label="Practical neutral band")
    top.boxplot(values, tick_labels=[GROUP_LABELS[g] for g in groups], showfliers=False,
                patch_artist=True, boxprops={"facecolor": "#c7e4ea", "edgecolor": "#214554"},
                medianprops={"color": "#123c52", "linewidth": 2})
    for i, series in enumerate(values, 1):
        x = i + np.linspace(-0.15, 0.15, len(series))
        top.scatter(x, series, s=6, color="#294968", alpha=0.25, linewidths=0)
    top.axhline(0, color="#737b87", linewidth=0.8)
    top.set_yscale("symlog", linthresh=1e-4)
    top.set_ylabel("Δ Combined Fitness\n(symmetric log scale)")
    top.legend(frameon=False, loc="upper right", fontsize=8)
    top.grid(axis="y", alpha=0.24)

    start = np.zeros(len(groups))
    for label, color in zip(("improved", "neutral", "degraded"), COLORS, strict=True):
        rates = [100 * summary["screen_groups"][g]["discovery"][label] /
                 summary["screen_groups"][g]["n"] for g in groups]
        bottom.bar(range(1, len(groups)+1), rates, bottom=start, color=color, label=label.capitalize(),
                   width=0.69)
        start += rates
    bottom.set(ylim=(0, 100), ylabel="Numerical sign of Δ (%)")
    bottom.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False)
    bottom.grid(axis="y", alpha=0.24)
    save(fig, output / "neighborhood-distributions.png")


def scaling_plot(output, summary):
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.0), layout="constrained")
    fig.suptitle("Size and strength sweeps", fontsize=16, fontweight="bold")
    columns = [
        ("Size sweep · strength 8", "Requested edited codes", [1, 17, 108, 512, 1024, 5414],
         lambda value: f"{value}x8"),
        ("Strength sweep · 108 requested codes", "Maximum Q8 step", [1, 4, 8, 16, 32],
         lambda value: f"108x{value}"),
    ]
    for col, (title, xlabel, x, key) in enumerate(columns):
        top, bottom = axes[:, col]
        data = [summary["screen_gradient_free"][key(v)] for v in x]
        for field, name, color in [
            ("any_output_change", "Any greedy byte changed", "#087082"),
            ("atlas_changes", "Atlas cell changed", "#ad5921"),
        ]:
            top.plot(x, [100 * d[field] / d["n"] for d in data], marker="o", label=name, color=color)
        top.plot(x, [100 * d["distances"]["functional_distance"]["median"] for d in data],
                 linestyle="--", marker=".", label="Median changed bytes", color="#6048a1")
        top.set(title=title, ylabel="Probes or bytes (%)", ylim=(-3, 104))
        top.legend(frameon=False, loc="center right", bbox_to_anchor=(0.98, 0.64), fontsize=8)
        bands_by_group = {group: [summary["screen_by_scale"][f"{group}/{key(v)}"]["validation_final_exact"]
                                  for v in x] for group in ("frozen_core", "full_training")}
        identical = bands_by_group["frozen_core"] == bands_by_group["full_training"]
        for group, bands in bands_by_group.items():
            if identical and group == "full_training":
                continue
            color = "#5842a4" if group == "frozen_core" else "#007d68"
            label = "Both trained cohorts" if identical else GROUP_LABELS[group].replace("\n", " ")
            bottom.plot(x, [100 * d["median"] for d in bands], marker="o", color=color, label=label)
            bottom.fill_between(x, [100*d["q1"] for d in bands], [100*d["q3"] for d in bands],
                                color=color, alpha=0.15)
        bottom.set(xlabel=xlabel, ylabel="Trained validation raw exact (%)", ylim=(0, 103))
        bottom.legend(frameon=False, loc="lower left", fontsize=8)
        for axis in (top, bottom):
            axis.set_xscale("log")
            axis.set_xticks(x, [f"{v:,}" for v in x])
            axis.tick_params(axis="x", labelsize=9)
            axis.grid(alpha=0.23)
    save(fig, output / "mutation-scaling.png")


def tensor_plot(output, tensors, summary):
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.6), layout="constrained")
    fig.suptitle("Tensor interventions · public Character Selection", fontsize=16, fontweight="bold")
    ops = ("mutate", "zero", "reset")
    scopes = [("tensor_untrained", "Untrained"), ("tensor_trained", "Trained")]
    delta = [np.array([[100 * summary[key][f"{g}/{o}"]["validation_exact_delta"]["median"]
                       for o in ops] for g in tensors]) for key, _ in scopes]
    cap = max(1.0, *(np.abs(m).max() for m in delta))
    for row, (key, label) in enumerate(scopes):
        improved = np.array([[100 * summary[key][f"{g}/{o}"]["discovery"]["improved"] /
                              summary[key][f"{g}/{o}"]["n"] for o in ops] for g in tensors])
        for col, data, title, cmap, norm in [
            (0, delta[row], "Median Δ raw exact (pp)", "RdBu", TwoSlopeNorm(vmin=-cap, vcenter=0, vmax=cap)),
            (1, improved, "Combined improvements (%)", "GnBu", matplotlib.colors.Normalize(0, 100)),
        ]:
            axis = axes[row, col]
            image = axis.imshow(data, cmap=cmap, norm=norm, aspect="auto")
            axis.set_title(f"{label} · {title}", fontsize=11)
            axis.set_xticks(range(3), ["108 × 8", "Zero", "Reset"])
            axis.set_yticks(range(len(tensors)), [t.replace("_", " ").title() for t in tensors])
            for i, line in enumerate(data):
                for j, value in enumerate(line):
                    rgba = image.cmap(image.norm(value))
                    luminance = 0.21 * rgba[0] + 0.72 * rgba[1] + 0.07 * rgba[2]
                    axis.text(j, i, f"{value:.1f}", ha="center", va="center",
                              color="white" if luminance < 0.49 else "#102233")
        for ax in axes[row]:
            ax.tick_params(length=0)
    save(fig, output / "tensor-sensitivity.png")


def slice_plot(output, groups, rows):
    from matplotlib.ticker import FormatStrFormatter

    fig, axes = plt.subplots(2, 3, figsize=(11.4, 7.4), layout="constrained", sharex=True, sharey=True)
    fig.suptitle("Local 2D Q8 parameter slices", fontsize=16, fontweight="bold")
    cap = max(1e-4, max(abs(r["delta_discovery_combined"]) for r in rows))
    norm = SymLogNorm(linthresh=1e-5, vmin=-cap, vmax=cap)
    for group, axis in zip(groups, axes.flat, strict=True):
        values = np.full((7, 7), np.nan)
        for r in rows:
            if r["group"] == group:
                x, y = (r["settings"][k] for k in ("x", "y"))
                values[y+3, x+3] = r["delta_discovery_combined"]
        assert np.isfinite(values).all() and values[3, 3] == 0
        image = axis.imshow(values, origin="lower", extent=(-3.5, 3.5, -3.5, 3.5),
                            cmap="RdBu", norm=norm, interpolation="nearest")
        axis.scatter(0, 0, s=50, facecolors="none", edgecolors="#101d2d", linewidths=1.2)
        axis.set_title(GROUP_LABELS[group].replace("\n", " "))
        axis.set_xticks(range(-3, 4))
        axis.set_yticks(range(-3, 4))
    fig.supxlabel("Attention direction multiplier (fixed 512-code direction)")
    fig.supylabel("Output head direction multiplier")
    cbar = fig.colorbar(image, ax=axes, fraction=0.032, label="Δ Combined (symmetric log scale)")
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.1g"))
    save(fig, output / "local-q8-slices.png")


def plot(output, groups, tensors, summary, screen, cuts):
    neighborhood_plot(output, groups, summary, screen)
    scaling_plot(output, summary)
    tensor_plot(output, tensors, summary)
    slice_plot(output, groups, cuts)
