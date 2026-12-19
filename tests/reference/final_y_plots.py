"""Plot the two public budgets and the reserved conditions with their different decision rules."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from final_y_audit import ARMS, SCOPES, TASKS, load
from landscape_rs_plots import save

METHODS = ("Random", "Standard", "Multi-scale", "MAP-Elites", "MAP + 50%", "FP32 ES", "Latent ES", "Projected ES")
TASK_NAMES = {"character": "Character Selection", "retrieval": "Retrieval"}
SCOPE_NAMES = dict(zip(SCOPES, ("Full Model", "Frozen Core", "Output-only"), strict=True))
COLORS = ("#216889", "#b5632b", "#6a5499", "#37796e")
CONDITIONS = ("base", "wording", "delimiters", "order", "input_symbols", "target_coding", "both_symbols")


def public(summary, directory):
    fig, grid = plt.subplots(2, 3, layout="constrained", figsize=(13.8, 7.3), sharex=True)
    x = np.arange(len(ARMS))
    for row, task in enumerate(TASKS):
        baseline = summary["rules"][f"{task}_baseline"]
        group = summary["six_seed_groups"][task]
        top = max(group[s][t][a]["primary"]["maximum"] for s in SCOPES
                  for t in ("main", "extended") for a in ARMS)
        limit = min(105, 100 * max(top + 0.06, baseline + 0.08))
        for col, scope in enumerate(SCOPES):
            ax = grid[row, col]
            for j, (tier, title, color) in enumerate((
                ("main", "98,256 logits", COLORS[0]), ("extended", "239,136 logits", COLORS[1]),
            )):
                data = [group[scope][tier][a]["primary"] for a in ARMS]
                y, lo, hi = [np.array([100*r[k] for r in data]) for k in ("median", "minimum", "maximum")]
                ax.errorbar(x + (j-0.5)*0.28,y,yerr=[y-lo,hi-y],fmt="o",capsize=3,markersize=4,
                            color=color,label=title,linewidth=1.5)
            ax.axhline(100*baseline,linestyle=":",color="#666f79",linewidth=1)
            ax.set(ylim=(-1.5,limit))
            ax.grid(axis="y", alpha=0.2)
            if row == 0:
                ax.set_title(SCOPE_NAMES[scope], fontsize=11, weight="bold")
            if col == 0:
                ax.set_ylabel(f"{TASK_NAMES[task]}\nQ8 primary exact (%)")
            if row == 1:
                ax.set_xticks(x, METHODS, rotation=35, ha="right", fontsize=8)
    grid[0,2].legend(frameon=False, loc="best", fontsize=8)
    fig.suptitle("Final comparison · public validation median and range over six seeds",fontsize=15,weight="bold")
    save(fig,directory/"public-comparison.png")


def heldout(summary, directory):
    manifest=load(directory/"finalists.json")
    with (directory/"heldout-by-bank.csv").open() as stream:
        rows={(r["slot"],r["condition"]):float(r["primary"]) for r in csv.DictReader(stream)}
    fig, axes=plt.subplots(1,2,layout="constrained",figsize=(11.9,4.6),sharey=True)
    for ax, task in zip(axes,TASKS,strict=True):
        search=min((r for r in manifest["slots"] if r["benchmark"]==task and r["role"]=="untrained_search"),
                   key=lambda r:(-r["public_primary"],-r["public_combined"],r["id"]))
        labels=[(search["name"],"Best search by public rank")]
        labels += [(f"{task}-trained_reference-{scope}", SCOPE_NAMES[scope]+" trained") for scope in SCOPES]
        for (slot,title),color,marker in zip(labels,COLORS,("o","s","^","D"),strict=True):
            ax.plot(range(7),[100*rows[(slot,c)] for c in CONDITIONS],color=color,marker=marker,
                    markersize=4,linewidth=1.45,label=title)
        bounds=summary["rules"]
        cutoff=bounds[f"{task}_baseline"]+bounds["minimum_gain"]+bounds["primary_radius"]
        ax.axhline(100*cutoff,color="#626b76",linestyle=":",linewidth=1,label="Per-bank qualifying cutoff")
        ax.set_title(TASK_NAMES[task])
        ax.set_xticks(range(7),["Base","Wording","Delimiters","Order","Input symbols","Target codes","Both recoded"],
                     rotation=30, ha="right", fontsize=8)
        ax.set_ylim(-3,104)
        ax.grid(axis="y",alpha=0.2)
    axes[0].set_ylabel("Held-out primary exact (%)")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",frameon=False,ncols=3,fontsize=8)
    fig.suptitle("Reserved generalization banks · 1,024 new tags per condition",fontsize=15,weight="bold")
    save(fig,directory/"heldout-confirmation.png")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    options=parser.parse_args()
    data=load(options.directory/"summary.json")
    public(data,options.directory)
    heldout(data,options.directory)
