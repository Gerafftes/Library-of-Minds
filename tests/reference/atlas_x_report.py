"""Compare Experiment X methods on frozen primary and secondary passive atlases."""

import argparse
from collections import Counter
import csv
import itertools
from pathlib import Path
from statistics import mean, median
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from atlas_x_audit import ARMS, CHECKS, LAYOUTS, LOGITS, N, RATES, SCOPES, SEEDS, TASKS
from atlas_x_audit import audit_history, cell, load, ranking, runs
from train_frozen_core import ROOT, json_bytes, write_shared


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def passive_atlases(trace):
    values = {}
    for layout, (side, _, _) in LAYOUTS.items():
        elites = {}
        for event in trace:
            index = cell(event["profile"], layout)
            elites[index] = min(elites.get(index, event), event, key=ranking)
        qd = sum(e["profile"]["legacy"]["primary"] for e in elites.values())
        values[layout] = dict(layout=layout, grid_side=side, occupied=len(elites), coverage=len(elites) / side**2,
                              qd_score=qd, mean_elite_quality=qd / len(elites),
                              cell_ids="|".join(map(str, sorted(elites))))
    return values


def operators(context, trace):
    groups = {}
    for event in trace:
        groups.setdefault(event["origin"]["operator"], []).append(event)
    entries = []
    for kind, group in sorted(groups.items()):
        changed = [e for e in group if e["parent_cell"] is not None]
        n = len(changed)
        switches = sum(e["cell"] != e["parent_cell"] for e in changed)
        entries.append(dict(
            **context, operator=kind, proposals=len(group), unique_addresses=len({e["id"] for e in group}),
            new_cells=sum(e["new_primary_cell"] for e in group), parent_comparisons=n,
            cell_switches=switches, cell_switch_fraction=switches / n if n else None,
            median_changed_legacy_bytes_fraction=median(e["changed_legacy_bytes"] / 48 for e in changed) if n else None,
            mean_changed_codes=mean(e["origin"]["changed_codes"] for e in changed) if n else None,
            mean_signed_q8_l1=mean(e["origin"]["signed_l1"] for e in changed) if n else None,
        ))
    return entries


def key(row):
    return row["benchmark"], row["scope"], row["seed"]


def paired(before, after, name):
    delta = {key(r): r[name] for r in after}
    for row in before:
        delta[key(row)] -= row[name]
    blocks = {}
    for (task, scope), entries in itertools.groupby(sorted(delta), key=lambda k: k[:2]):
        blocks[(task, scope)] = [delta[k] for k in entries]
    assert len(blocks) * len(SEEDS) == len(delta) and all(len(v) == 2 for v in blocks.values())
    draws = [[2 * a, a + b, a + b, 2 * b] for a, b in blocks.values()]
    samples = [sum(z) / len(delta) for z in itertools.product(*draws)]
    return dict(
        paired_runs=len(delta), mean=mean(delta.values()), median=median(delta.values()),
        wins=sum(d > 0 for d in delta.values()), ties=sum(d == 0 for d in delta.values()),
        losses=sum(d < 0 for d in delta.values()), bootstrap_95=np.quantile(samples, [0.025, 0.975]).tolist(),
        per_task={t: mean(v for (task, _, _), v in delta.items() if task == t)
                  for t in dict.fromkeys(k[0] for k in delta)},
    )


def outcome(evidence):
    if evidence["mean"] >= 1 and evidence["bootstrap_95"][0] > 0:
        return "supported"
    if evidence["bootstrap_95"][1] < 1:
        return "refuted"
    return "open"


def analyze_hypotheses(contrasts, alternate, rows, contributors, random_reaction):
    verdicts = {}
    for label, method in (("too_few_mutated_codes", "map_count"), ("insufficient_mutation_strength", "map_strength"),
                          ("insufficient_global_exploration", "map_i50"), ("unsuitable_parent_selection", "map_balance")):
        verdicts[label] = dict(status=outcome(contrasts[method]), contrast=method, coverage_cells=contrasts[method])
    fine = contrasts["map_fine"]
    original_gap = alternate["primary_10"]
    fine_gap = alternate["historical_20"]
    if outcome(fine) == "supported":
        coarse = "supported"
    elif original_gap["bootstrap_95"][0] > 0 and fine_gap["bootstrap_95"][0] > 0 and outcome(fine) == "refuted":
        coarse = "refuted"
    else:
        coarse = "open"
    verdicts["coarse_resolution"] = dict(status=coarse, active_20=fine, random_advantage_at_10=original_gap,
                                        random_advantage_at_20=fine_gap)
    reaction_shares = {t: bins[0] / sum(bins.values()) for t, bins in random_reaction.items()}
    verdicts["feature_imbalance"] = dict(
        status="supported" if all(x >= 0.95 for x in reaction_shares.values()) else "open",
        first_reaction_bin_fraction=reaction_shares,
    )
    multi = {(r["operator"], *key(r)): r for r in contributors if r["method"] == "map_multi"}
    local_baseline = median(r["mutation_cell_switch_fraction"] for r in rows if r["method"] == "map_original")
    jump_deltas, byte_deltas = [], []
    for task, scope, seed in itertools.product(TASKS, SCOPES, SEEDS):
        primary = multi.get(("local_17x8", task, scope, seed))
        jump = multi.get(("jump_5414x32", task, scope, seed))
        if primary and jump:
            jump_deltas.append(jump["cell_switch_fraction"] - primary["cell_switch_fraction"])
            byte_deltas.append(jump["median_changed_legacy_bytes_fraction"] - primary["median_changed_legacy_bytes_fraction"])
    switch_gain, byte_gain = median(jump_deltas), median(byte_deltas)
    verdicts["similar_neighbors"] = dict(
        status="supported" if local_baseline <= 0.10 and switch_gain >= 0.20 and byte_gain >= 0.10 else "open",
        original_local_switch_median=local_baseline, multi_jump_minus_local_switch_median=switch_gain,
        multi_jump_minus_local_changed_bytes_median=byte_gain,
    )
    changes = [outcome(contrasts[name]) for name in ("map_answer", "map_combined")]
    verdicts["feature_quality_incompatibility"] = dict(
        status="supported" if "supported" in changes else "refuted" if all(s == "refuted" for s in changes) else "open",
        active_answer_axes=contrasts["map_answer"], active_combined_rank=contrasts["map_combined"],
    )
    return verdicts


def selection(method, rows):
    maps = method.startswith("map_")
    mutations = {
        "random": [],
        "map_count": [(1.0, 108, 8)],
        "map_strength": [(1.0, 17, 32)],
    }
    multi = [(0.60, 17, 8), (0.30, 108, 16), (0.10, 5414, 32)]
    local = [(1.0, 17, 8)]
    operators = mutations.get(method, multi if "multi" in method else local)
    return dict(
        name=method, parent_policy=("least_used_cell" if method == "map_balance" else "uniform_occupied_cells")
        if maps else ("eight_best_unique" if method != "random" else None),
        active_grid={"map_fine": "historical_20", "map_answer": "answer_10"}.get(method, "primary_10") if maps else None,
        elite_rank="combined" if method == "map_combined" else "actual_then_log_target",
        post_warmup_immigrants_percent=RATES.get(method, 0),
        mutation_operators=[dict(probability=p, count=n, strength=s) for p, n, s in operators],
        finalists=[dict(benchmark=r["benchmark"], scope=r["scope"], seed=r["seed"], id=r["discovery_winner"],
                         archive_member=f'runs/{r["benchmark"]}-{r["scope"]}-{r["seed"]}/{method}.babel')
                   for r in rows if r["method"] == method],
    )


def report(work, output, pack):
    history = audit_history(work)
    run_rows, atlas_rows, curve_rows, op_rows = [], [], [], []
    random_reaction = {t: Counter() for t in TASKS}
    random_diversity = {t: Counter() for t in TASKS}
    for data, winner, verified in runs(work):
        context = dict(benchmark=data["benchmark"], scope=data["scope"], seed=data["initialization"], method=data["method"])
        trace = data["trace"]
        atlases = passive_atlases(trace)
        primary = atlases["primary_10"]
        ops = operators(context, trace)
        op_rows.extend(ops)
        parent_count = sum(r["parent_comparisons"] for r in ops)
        switches = sum(r["cell_switches"] for r in ops)
        corrected = winner["profile"]["corrected"]
        run_rows.append(dict(
            **context, immigrant_percent=data["rate"], occupied=primary["occupied"], qd_score=primary["qd_score"],
            mean_elite_quality=primary["mean_elite_quality"],
            best_legacy_task_score=max(e["profile"]["legacy"]["primary"] for e in trace),
            new_cells_per_10000_logits=primary["occupied"] * 10000 / (N * LOGITS),
            unique_addresses=data["unique_addresses"], mutation_candidates=parent_count,
            mutation_cell_switch_fraction=switches / parent_count if parent_count else None,
            discovery_winner=winner["id"], best_discovery_combined=corrected["combined"],
            best_discovery_raw_exact=max(e["profile"]["corrected"]["raw_exact"] for e in trace),
            validation_combined=verified["combined"], validation_raw_exact=verified["raw_exact"],
            validation_pair_exact=verified["pair_exact"], validation_order_invariant_exact=verified["order_invariant_exact"],
            validation_logits=(512 if data["benchmark"] == "character" else 768),
            elapsed_seconds=data["elapsed_seconds"], **data["work"],
        ))
        atlas_rows.extend(dict(**context, **profile) for profile in atlases.values())
        curve_rows.extend(dict(**context, candidates=n, logits=n * LOGITS, occupied=trace[n-1]["occupied"]) for n in CHECKS)
        if context["method"] == "random":
            independent = [e["cell"] for e in trace if e["origin"]["operator"] == "immigrant"]
            random_reaction[context["benchmark"]].update(i // 10 for i in independent)
            random_diversity[context["benchmark"]].update(i % 10 for i in independent)
    assert len(run_rows) == len(TASKS) * len(SCOPES) * len(SEEDS) * len(ARMS)
    methods = {}
    base = [r for r in run_rows if r["method"] == "map_original"]
    for name in ARMS:
        full = [r for r in run_rows if r["method"] == name]
        entry = dict(
            mean_cells=mean(r["occupied"] for r in full),
            mean_qd=mean(r["qd_score"] for r in full),
            mean_best_combined=mean(r["best_discovery_combined"] for r in full),
            per_task={task: dict(
                occupied_median=median(r["occupied"] for r in full if r["benchmark"] == task),
                occupied_range=[f(r["occupied"] for r in full if r["benchmark"] == task) for f in (min, max)],
                median_qd=median(r["qd_score"] for r in full if r["benchmark"] == task),
                best_validation_raw=max(r["validation_raw_exact"] for r in full if r["benchmark"] == task),
                best_validation_order_invariant=max(
                    (r["validation_order_invariant_exact"] for r in full if r["benchmark"] == task
                     and r["validation_order_invariant_exact"] is not None), default=None),
            ) for task in TASKS},
        )
        methods[name] = entry
    contrasts = {name: paired(base, [r for r in run_rows if r["method"] == name], "occupied") for name in ARMS}
    unions = {}
    gaps = {}
    for layout in LAYOUTS:
        matching = [r for r in atlas_rows if r["layout"] == layout]
        gaps[layout] = paired([r for r in matching if r["method"] == "map_original"],
                              [r for r in matching if r["method"] == "random"], "occupied")
        unions[layout] = {task: {name: len({c for r in matching if r["method"] == name and r["benchmark"] == task
                                           for c in r["cell_ids"].split("|")}) for name in ARMS} for task in TASKS}
    order = sorted(methods, key=lambda n: (
        -methods[n]["mean_cells"], -methods[n]["mean_qd"], -methods[n]["mean_best_combined"], n))
    hypotheses = analyze_hypotheses(contrasts, gaps, run_rows, op_rows, random_reaction)
    setup = sum(load(p)["setup_transformer_calls"] for p in (work / "runs").glob("*/stratum.json"))
    setup_bytes = sum(load(p)["setup_prompt_bytes"] for p in (work / "runs").glob("*/stratum.json"))
    summary = dict(
        runs=len(run_rows), ordered_methods=order, for_step_11=order[0],
        best_map_elites=next(n for n in order if n.startswith("map_")),
        methods=methods, primary_contrasts=contrasts, random_minus_map_by_atlas=gaps,
        occupied_unions=unions, hypotheses=hypotheses, random_reaction_bin_counts=random_reaction,
        random_diversity_bin_counts=random_diversity,
        logical_logits=sum(r["logical_logits"] for r in run_rows),
        physical_transformer_calls=sum(r["transformer_calls"] for r in run_rows) + setup,
        physical_transformer_prompt_bytes=sum(r["transformer_prompt_bytes"] for r in run_rows) + setup_bytes,
        physical_head_readouts=sum(r["physical_head_readouts"] for r in run_rows),
        validation_logits=sum(r["validation_logits"] for r in run_rows),
        profile_cache_hits=sum(r["profile_cache_hits"] for r in run_rows),
    )
    output.mkdir(parents=True, exist_ok=True)
    for name, records in (("historical-pairs", history), ("by-run", run_rows), ("passive-atlases", atlas_rows),
                          ("coverage-curves", curve_rows), ("operators", op_rows)):
        write_rows(output / f"{name}.csv", records)
    write_shared(output / "summary.json", json_bytes(summary))
    write_shared(output / "step-11-selection.json", json_bytes(dict(
        selection="primary_cells_then_qd_then_discovery_combined",
        overall=selection(summary["for_step_11"], run_rows),
        map_elites=selection(summary["best_map_elites"], run_rows),
    )))
    if pack:
        files = [work / "provenance.json", *sorted(work.glob("historical-*.json"))]
        files += sorted((work / "runs").glob("*/*"))
        with ZipFile(output / "atlas-x-audit.zip", "w") as archive:
            for path in files:
                archive.writestr(ZipInfo(str(path.relative_to(work))), path.read_bytes(), compress_type=ZIP_DEFLATED)
    print(f"Verified {len(run_rows)} paired runs and {len(run_rows) * N:,} candidate identities.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    report(args.work, args.output, args.pack)
