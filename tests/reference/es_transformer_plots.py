"""Plot ES and the four Experiment T baselines at matched recovery costs."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from landscape_rs_plots import save
from recovery_t_plots import METHODS

ES = (
    ("fp32", "FP32 ES", "#235697", "o"),
    ("latent_q8", "Latent FP32/Q8 ES", "#c35b09", "s"),
    ("projected_q8", "Projected Q8 ES", "#ae2d73", "D"),
)


def recovery_overlay(report, output):
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.2), layout="constrained", sharey=True)
    fig.suptitle("Recovery of Character Selection at matched search budgets", fontsize=15, fontweight="bold")
    handles = {}
    for axis, group in zip(axes, ("moderate", "severe"), strict=True):
        data = report["readouts"]["recovery"][group]
        for origin, methods, style in (("matched_t", METHODS, "--"), ("es", ES, "-")):
            for key, name, color, marker in methods:
                points = data[origin][key]
                x = [96 * p["evaluations"] for p in points]
                line, = axis.plot(x, [100 * p["median"] for p in points],
                                  linestyle=style, color=color, marker=marker, markersize=5,
                                  markerfacecolor="white", linewidth=1.6, label=name)
                handles[key] = line
        axis.set(title=f"{group.capitalize()} damage · four starts", xlabel="Discovery logits evaluated", ylim=(-3, 105))
        axis.set_xticks(x, [f"{v:,}" for v in x])
        axis.set_yticks([0, 25, 50, 75, 95, 100])
        axis.axhline(95, color="#67717a", linestyle=":", linewidth=0.8)
        axis.grid(axis="y", alpha=0.18)
    axes[0].set_ylabel("Median public validation raw exact (%)")
    fig.legend([handles[t[0]] for t in ES + METHODS], [t[1] for t in ES + METHODS],
               ncols=4, frameon=False, loc="outside lower center", fontsize=9)
    save(fig, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    recovery_overlay(json.loads(args.summary.read_bytes()), args.output)
