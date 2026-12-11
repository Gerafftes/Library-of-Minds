"""Plot the measured damage and recovery curves for Experiment T."""

from landscape_rs_plots import save

import matplotlib.pyplot as plt
import numpy as np

METHODS = (
    ("random_search", "Random Search", "#086e86", "o"),
    ("hill_climbing", "Hill Climbing", "#a95021", "s"),
    ("standard_evolution", "Standard Evolution", "#007d68", "^"),
    ("map_elites", "MAP-Elites", "#684dac", "D"),
)
TENSOR_LABELS = {
    "token_embedding": "Token\nembedding", "position_embedding": "Position\nembedding",
    "attention": "Attention", "feedforward": "Feedforward", "layer_norm": "LayerNorm",
    "biases": "Biases", "output_head": "Output head", "full_model": "Full model",
}


def band(axis, x, distributions, color, label, marker="o", linestyle="-"):
    line, = axis.plot(x, [100 * d["median"] for d in distributions], marker=marker,
                     linewidth=1.6, markersize=4, color=color, label=label, linestyle=linestyle)
    axis.fill_between(x, [100 * d["q1"] for d in distributions],
                      [100 * d["q3"] for d in distributions], color=color, alpha=0.13)
    return line


def damage_plot(output, report):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    fig.suptitle("Loss of Character Selection under Q8 damage", fontsize=16, fontweight="bold")
    threshold = 100 * report["retention_threshold"]
    for mechanism, label, color, marker, style in (
        ("independent", "Independent", "#086e86", "o", "-"),
        ("chain", "Cumulative chains", "#a95021", "+", "--"),
    ):
        stages = report["damage"]["families"][mechanism]["stages"]
        x = [step["percent"] for step in stages]
        band(left, x, [step["accuracy"] for step in stages], color, label, marker, style)
        if mechanism == "independent":
            end = stages[-1]["accuracy"]
            errors = [[100 * (end["median"]-end["min"])], [100 * (end["max"]-end["median"])]]
            left.errorbar([100], [100 * end["median"]], yerr=errors, fmt="none",
                          color=color, capsize=3, linewidth=1)
    left.set_xscale("log")
    left.set_xticks(x, [f"{value:g}" for value in x], fontsize=8)
    left.set(title="Signed edits · magnitude 1–32", xlabel="Requested changed codes (%)",
             ylabel="Public validation raw exact (%)")
    left.legend(frameon=False, loc="lower left", fontsize=8)
    resets = report["damage"]["resets"]
    order = list(TENSOR_LABELS)
    x = np.arange(len(order))
    values = [resets[name]["accuracy"] for name in order]
    percent = lambda k: np.array([100 * v[k] for v in values])
    middle = percent("median")
    right.bar(x, middle, color="#b4dae2", edgecolor="#358299", width=0.7)
    right.errorbar(x, middle, yerr=[middle - percent("q1"), percent("q3") - middle],
                   color="#173b52", capsize=3, fmt="none")
    right.set_xticks(x, [TENSOR_LABELS[n] for n in order], rotation=27, ha="right", fontsize=8)
    right.set(title="Reinitialization · 100% of each selected scope")
    for axis in (left, right):
        axis.axhline(threshold, color="#1e394a", linewidth=0.8, linestyle="--")
        axis.axhline(25, color="#6e7480", linewidth=0.8, linestyle=":")
        axis.set_ylim(-3, 104)
        axis.grid(axis="y", alpha=0.2)
    fig.supxlabel("Median and interquartile range across eight seeds · "
                  "final independent whisker is min–max · dashed 95% retention gate", fontsize=9)
    save(fig, output / "damage-curves.png")


def recovery_plot(output, report):
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6), layout="constrained", sharex=True)
    fig.suptitle("Recovery from fixed damaged Q8 addresses", fontsize=16, fontweight="bold")
    handles = []
    for col, severity in enumerate(("moderate", "severe")):
        top, bottom = axes[:, col]
        for key, name, color, marker in METHODS:
            data = report["curves"][severity][key]
            x = [r["optimization_logits"] for r in data]
            handle = band(top, x, [r["accuracy"] for r in data], color, name, marker)
            band(bottom, x, [r["recovered_fraction"] for r in data], color, name, marker)
            if col == 0:
                handles.append(handle)
        top.set(title=f"{severity.capitalize()} damage · four starts", ylim=(-3, 104),
                ylabel="Public validation raw exact (%)")
        top.axhline(100 * report["retention_threshold"], color="#324253", linewidth=0.8, linestyle="--")
        bottom.set(xlabel="Discovery optimization logits (log scale)", ylabel="Lost accuracy recovered (%)")
        bottom.axhline(0, color="#415166", linewidth=0.8)
        bottom.axhline(100, color="#6e7480", linewidth=0.8, linestyle=":")
        for axis in (top, bottom):
            axis.axvline(8 * 96, color="#778596", linewidth=0.8, linestyle=":")
            axis.set_xscale("log")
            ticks = [96, 768, 2496, 9984, 24000]
            axis.set_xticks(ticks, [f"{i:,}" for i in ticks], fontsize=8)
            axis.grid(axis="y", alpha=0.22)
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
    save(fig, output / "recovery-curves.png")


def plot(output, report):
    damage_plot(output, report)
    recovery_plot(output, report)
