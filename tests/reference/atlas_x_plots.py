"""Plot primary coverage and the sensitivity of paired ordering to passive atlas definitions."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from atlas_x_audit import load
from landscape_rs_plots import save

TASKS = (("character", "Character Selection", "#236b92"), ("retrieval", "Retrieval", "#b76528"))
SHORT = (
    ("random", "Random Search"),
    ("standard", "Standard Evolution"),
    ("map_original", "MAP-Elites original"),
    ("map_multi", "MAP-Elites multi-scale"),
    ("map_i25", "MAP-Elites + 25% newcomers"),
    ("standard_multi", "Standard Evolution multi-scale"),
)
LAYOUT_NAMES = (
    ("primary_10", "Primary 10 × 10"),
    ("historical_5", "Historical axes · 5 × 5"),
    ("historical_20", "Historical axes · 20 × 20"),
    ("input_tv_10", "Diversity × input sensitivity"),
    ("answer_10", "Answer mass × conditional accuracy"),
    ("position_10", "Diversity × position sensitivity"),
)


def primary(summary, output):
    fig, (left, right) = plt.subplots(1, 2, layout="constrained", figsize=(12.2, 4.65))
    methods = summary["methods"]
    y = np.arange(len(SHORT))
    dose = ("map_original", "map_i10", "map_i25", "map_i50", "random")
    for j, (task, name, color) in enumerate(TASKS):
        bounds = [methods[key]["per_task"][task]["occupied_median"] for key, _ in SHORT]
        left.barh(y + (j - 0.5) * 0.32, bounds, height=0.28, color=color, label=name)
        checkpoints = [methods[key]["per_task"][task] for key in dose]
        values = np.array([row["occupied_median"] for row in checkpoints])
        low, high = np.array([row["occupied_range"] for row in checkpoints]).T
        right.errorbar([0, 10, 25, 50, 100], values, yerr=[values - low, high - values], color=color,
                       marker="o", markersize=4, capsize=3, linewidth=1.5, label=name)
    left.set(title="Six search policies", xlabel="Median cells per run")
    left.set_yticks(y, [name for _, name in SHORT])
    left.invert_yaxis()
    right.set(title="MAP-Elites with fixed newcomer rates", xlabel="Post-warm-up newcomers (%)",
              ylabel="Cells per run · median and range", ylim=(0, None))
    right.set_xticks([0, 10, 25, 50, 100], ["0", "10", "25", "50", "100\nRandom Search"])
    right.legend(frameon=False, loc="best", fontsize=9)
    left.grid(axis="x", alpha=0.2)
    right.grid(axis="y", alpha=0.2)
    fig.suptitle("Primary Atlas · same 31,616 discovery logits per run", fontsize=15, fontweight="bold")
    save(fig, output / "primary-comparison.png")


def sensitivity(summary, output):
    fig, axis = plt.subplots(figsize=(9.6, 4.6), layout="constrained")
    y = np.arange(len(LAYOUT_NAMES))
    items = [summary["random_minus_map_by_atlas"][k] for k, _ in LAYOUT_NAMES]
    offset = np.zeros(len(items))
    for key, label, color in (("wins", "Random Search wins", "#236b92"),
                              ("ties", "Equal coverage", "#9aa5ae"),
                              ("losses", "Original MAP-Elites wins", "#bc672d")):
        counts = np.array([r[key] for r in items])
        axis.barh(y, counts, left=offset, height=0.62, label=label, color=color)
        for i in np.flatnonzero(counts):
            axis.text(offset[i] + counts[i] / 2, y[i], str(counts[i]),
                      color="white" if key != "ties" else "#192c3b", ha="center", va="center", fontweight="bold")
        offset += counts
    axis.set(title="Identical proposals, different passive atlas definitions", xlabel="Paired runs")
    axis.set_xticks([0, 3, 6, 9, 12])
    axis.set_yticks(y, [name for _, name in LAYOUT_NAMES])
    axis.invert_yaxis()
    fig.legend(loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    save(fig, output / "atlas-sensitivity.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = load(args.output / "summary.json")
    primary(report, args.output)
    sensitivity(report, args.output)
