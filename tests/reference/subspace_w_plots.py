"""Plot activation probes and parameter-space comparisons as distinct figures."""

import argparse
import csv
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np

from landscape_rs_plots import save
from subspace_w_activations import DIMS, load

COLORS = ("#1e6991", "#bf641e", "#6d4898", "#348472")


def activation_plots(output):
    profile = load(output / "activation-summary.json")["cohorts"]["untrained"]["profiles"]
    with (output / "activation-interventions.csv").open() as stream:
        interventions = [r for r in csv.DictReader(stream) if r["group"] == "trained_full"]
    fig, (left, right) = plt.subplots(1, 2, layout="constrained", figsize=(11.4, 4))
    for (basis, title), color in zip((("pca", "PCA"), ("random_ortho", "Random orthogonal"),
                                       ("neurons", "Highest-variance neurons")), COLORS):
        left.plot(DIMS, [100 * profile[basis][str(d)]["validation"] for d in DIMS],
                  color=color, marker="o", markersize=4, label=title)
    left.plot(DIMS, [100 * profile["pca"][str(d)]["position"] for d in DIMS],
              linestyle="--", color=COLORS[0], marker=".", label="PCA, shifted position")
    left.set(title="Untrained models · linear readout", xlabel="Activation dimensions",
             ylabel="Diagnostic validation accuracy (%)", ylim=(20, 65))
    left.legend(frameon=False, loc="upper left", fontsize=8)
    names = (("keep_pca", "Keep PCs"), ("remove_pca", "Remove PCs"),
             ("keep_neurons", "Keep neurons"), ("remove_neurons", "Remove neurons"))
    for (kind, title), color, marker in zip(names, COLORS, ("o", "s", "^", "x"), strict=True):
        accuracy = [100 * median(float(r["validation_raw_exact"]) for r in interventions
                                 if r["method"] == kind and int(r["dimensions"]) == d) for d in DIMS[:-1]]
        right.plot(DIMS[:-1], accuracy, color=color, marker=marker, markersize=4,
                   linestyle="--" if kind.startswith("remove") else "-", label=title)
    right.set(title="Fully trained models · original byte head", xlabel="Edited activation dimensions",
              ylabel="Validation raw exact (%)", ylim=(0, 105))
    right.legend(frameon=False, loc="lower left", ncols=2, fontsize=8)
    for axis, dimensions in ((left, DIMS), (right, DIMS[:-1])):
        axis.set_xscale("log", base=2)
        axis.set_xticks(dimensions, list(map(str, dimensions)))
        axis.axhline(25, linestyle=":", color="#6e777f", linewidth=1)
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle("Activation space · component probes and interventions", fontsize=15, weight="bold")
    save(fig, output / "activation-probes.png")


def parameter_plot(output):
    groups = load(output / "parameter-summary.json")["arms"]
    fig, (left, right) = plt.subplots(1, 2, layout="constrained", figsize=(11.4, 4.2))
    dims = [16, 64, 256, 1024]
    full = groups["full"]["108288"]["raw_exact"]
    if full["median"] == 0.25:
        left.axhline(25, color="#63717a", linestyle="--", label="Full space and balanced-answer reference")
    else:
        left.axhline(100 * full["median"], color="#63717a", linestyle="--", label="Full space median")
        left.axhline(25, color="#8f9498", linestyle=":", label="Balanced-answer reference")
    right.axhline(0, color="#63717a", linestyle="--", linewidth=1)
    positions = np.arange(len(dims))
    for i, (kind, label) in enumerate((("random", "Random basis"), ("discovery", "Discovery-fitted basis"))):
        x = positions + (-0.06 if i == 0 else 0.06)
        entries = [groups[kind][str(d)] for d in dims]
        raw = [e["raw_exact"] for e in entries]
        middle = np.array([100 * v["median"] for v in raw])
        bounds = np.array([[100 * v[k] for v in raw] for k in ("min", "max")])
        left.errorbar(x, middle, yerr=[middle - bounds[0], bounds[1] - middle],
                      marker="o", linewidth=1.5, capsize=3, label=label, color=COLORS[i])
        gain = [e["combined"] for e in entries]
        average = np.array([100 * v["paired_gain_mean"] for v in gain])
        ci = 100 * np.array([v["paired_bootstrap_95"] for v in gain]).T
        right.errorbar(x, average, yerr=[average - ci[0], ci[1] - average],
                       marker="o", linewidth=1.5, capsize=3, color=COLORS[i], label=label)
    left.set(title="Canonical Q8 accuracy · median and range", ylabel="Public validation raw exact (%)", ylim=(-2, 55))
    right.set(title="Combined Fitness · mean and paired 95% interval", ylabel="Gain over full space (score points)")
    for axis in (left, right):
        axis.set(xlabel="Parameter-space dimensions", xlim=(-0.3, len(dims) - 0.7))
        axis.set_xticks(positions, [f"{d:,}" for d in dims])
        axis.grid(axis="y", alpha=0.2)
    left.legend(frameon=False, fontsize=8)
    fig.suptitle("Parameter space · 232 discovery evaluations per arm", fontsize=15, weight="bold")
    save(fig, output / "parameter-search.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    activation_plots(args.output)
    parameter_plot(args.output)
