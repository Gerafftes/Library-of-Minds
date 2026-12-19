"""Freeze the Experiment Q cohort and summarize the native evaluator's JSONL."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
from zipfile import ZipFile

from generate_babel_reference import ADDRESS_BYTES, MAGIC
from train_frozen_core import (
    BATCH, ROOT, STEPS, configure_torch, json_bytes, preflight, sha256, tensor_inputs,
    train_arm, write_shared,
)

SEEDS = (226, 7, 73)
TASKS = {"character": ("raw_exact", 0.25), "retrieval": ("order_invariant_exact", 1 / 12)}
METRICS = (
    "target_log_probability", "answer_mass", "conditional_target_probability", "raw_exact",
    "pair_exact", "order_invariant_exact", "correct_reaction_rate", "combined",
)
SEARCH = ("random", "evolution", "map_elites")
TOLERANCE = 1e-10
PLAN = ROOT / "docs/phase-7.4-fitness-plan.md"


def load(data):
    return json.loads(data)


def verified_archive(path, checksum_file):
    expected = dict(line.split()[::-1] for line in checksum_file.read_text().splitlines())
    with path.open("rb") as stream:
        import hashlib
        assert hashlib.file_digest(stream, "sha256").hexdigest() == expected[path.name], path
    return ZipFile(path)


def prepare(args):
    import numpy as np
    import torch

    output = args.output
    models = output / "models"
    models.mkdir(parents=True)
    evidence = ROOT / "docs/results"
    members = []
    seen = {}

    def add(name, cohort, source, data, expected=None):
        assert data.startswith(MAGIC) and len(data) == len(MAGIC) + ADDRESS_BYTES + 32, name
        identity = sha256(data[:-32])
        assert data[-32:].hex() == identity, name
        assert expected is None or expected == identity, name
        if identity in seen:
            original = seen[identity]
            assert original["cohort"] == cohort, name
            original.setdefault("aliases", []).append(dict(name=name, source=source))
            return
        write_shared(models / f"{name}.babel", data)
        entry = dict(name=name, cohort=cohort, model_id=identity, source=source)
        members.append(entry)
        seen[identity] = entry

    for distribution in ("uniform", "seeded", "architecture_aware", "sparse"):
        for seed in SEEDS:
            name = f"random-{distribution}-{seed}"
            path = models / f"{name}.babel"
            subprocess.run([args.engine, "sample", distribution, str(seed), path], check=True)
            add(name, "random", f"{distribution}/{seed}", path.read_bytes())

    with verified_archive(args.phase72, evidence / "phase7-2/SHA256SUMS") as archive:
        for item in load(archive.read("finalists/selection.json"))["entrants"]:
            origin = item["origin"]
            if origin["source"] == "search" and origin["group"] != "random":
                member = f"finalists/{item['name']}.babel"
                add("evo-" + item["name"], "evolution", f"{args.phase72.name}:{member}",
                    archive.read(member), item["model_id"])
        for seed in (226, 73):
            for arm in ("full", "frozen-core", "output-only"):
                name = f"character-trained-{arm}-{seed}"
                member = f"finalists/{name}.babel"
                add("old-" + name, "historical_reference", f"{args.phase72.name}:{member}", archive.read(member))
    with verified_archive(args.phase73, evidence / "phase7-3/SHA256SUMS") as archive:
        manifest = load(archive.read("selected/selection.json"))
        assert manifest == load((evidence / "phase7-3/independent-selection.json").read_bytes())
        for item in manifest["entrants"]:
            if item["cohort"] == "map_elites":
                ident = item["model_id"]
                member = f"selected/{item['benchmark']}-{ident}.babel"
                add(f"map-{item['benchmark']}-{item['cell']:02d}-{ident[:8]}", "map_elites",
                    f"{args.phase73.name}:{member}", archive.read(member), ident)
    reference = evidence / "phase7-4/references"
    with verified_archive(reference / "retrieval-references.zip", reference / "SHA256SUMS") as archive:
        for seed in (226, 73):
            for arm in ("full", "frozen_core", "output_only"):
                member = f"{seed}/{arm}/model.babel"
                add(f"reference-retrieval-{arm}-{seed}", "retrieval_reference",
                    f"retrieval-references.zip:{member}", archive.read(member))

    configure_torch()
    preflight()
    banks = [load(subprocess.check_output([args.engine, "character-bank", split]))
             for split in ("training", "discovery")]
    rows = [row for bank in banks for tag in bank["tags"] for row in tag["rows"]]
    assert len(rows) == len({row["prompt"] for row in rows}) == 1120
    inputs = tensor_inputs({"rows": rows})
    labels = torch.tensor([row["target"] for row in rows])
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    anchors = output / "character_references"
    for seed in SEEDS:
        path = anchors / str(seed)
        indices = np.random.default_rng(seed + 9000).integers(len(labels), size=(STEPS, BATCH))
        train_arm(path, "copy", seed, "full", inputs, labels, indices, dict(
            git_commit=commit, task_dataset_sha256=sha256(json_bytes(rows)),
            minibatches_sha256=sha256(indices.astype("<i8", copy=False).tobytes()),
        ), experiment="phase-7.4-fitness-q-character-reference")
        artifact = path / "model.babel"
        quant = load(subprocess.check_output(
            [args.converter, "quantize", path / "model.safetensors", artifact]))
        write_shared(path / "quantization.json", json_bytes(quant))
        add(f"reference-character-full-{seed}", "character_reference",
            f"character_references/{seed}/model.babel", artifact.read_bytes(), quant["model_id"])
    assert Counter(m["cohort"] for m in members) == dict(
        random=12, evolution=12, map_elites=6, historical_reference=6,
        retrieval_reference=6, character_reference=3,
    )
    write_shared(output / "cohort.json", json_bytes(dict(
        plan_sha256=sha256(PLAN.read_bytes()), git_commit=commit,
        engine_binary_sha256=sha256(args.engine.read_bytes()), models=members,
    )))


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(order)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        for index in order[start:end]:
            result[index] = (start + end + 1) / 2
        start = end
    return result


def corr(xs, ys):
    if len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    return statistics.correlation(xs, ys)


def correlation(xs, ys):
    return dict(pearson=corr(xs, ys), spearman=corr(
        ranks([round(x, 10) for x in xs]), ranks([round(y, 10) for y in ys])))


def analyze(args):
    cohort = load((args.output / "cohort.json").read_bytes())
    assert cohort["plan_sha256"] == sha256(PLAN.read_bytes())
    header, *records = map(load, (args.output / "scores.jsonl").read_text().splitlines())
    assert header["fitness_version"] == "order-balanced-fitness-v1"
    assert len(records) == len(cohort["models"]) * 5 + 144 + 42
    records.sort(key=lambda r: (r["task"], r["bank"], r["cohort"], r["name"], r.get("mutation_seed", 0)))
    entries = {}
    mutations = []
    for r in records:
        if "parent_id" in r:
            mutations.append(r)
        else:
            key = (r["task"], r["bank"], r["name"])
            assert key not in entries, key
            entries[key] = r
    parents = {m["name"]: m for m in cohort["models"]}
    assert all(entries[task, split, name]["model_id"] == model["model_id"]
               for name, model in parents.items() for task in TASKS
               for split in ("discovery", "validation"))
    assert entries["character", "validation", "oracle"]["scores"]["raw_exact"] == 1
    assert entries["retrieval", "validation", "oracle"]["scores"]["order_invariant_exact"] == 1
    assert entries["character", "position_probe", "fixed_position"]["scores"]["raw_exact"] == 0
    assert entries["character", "position_probe", "oracle"]["scores"]["raw_exact"] == 1
    probes = Counter((r["task"], r["bank"]) for r in mutations)
    assert probes == {("character","discovery"):48,("character","validation"):48,("retrieval","discovery"):48}

    panels = {}
    for task, (primary, baseline) in TASKS.items():
        discovery = [r for (kind, bank, _), r in entries.items() if kind == task and bank == "discovery"]
        cohorts = sorted({r["cohort"] for r in discovery})
        panels[task] = {}
        for panel in ("complete", "search", *cohorts):
            pool = [r for r in discovery if panel == "complete" or r["cohort"] == panel
                    or (panel == "search" and r["cohort"] in SEARCH)]
            paired = [entries[task, "validation", r["name"]] for r in pool]
            dst = panels[task][panel] = {}
            for metric in METRICS:
                xs = [r["scores"][metric] for r in pool]
                if xs[0] is None:
                    dst[metric] = None
                    continue
                val = [r["scores"][primary] for r in paired]
                rank_values = [round(x, 10) for x in xs]
                counts = Counter(rank_values)
                highest = sorted(rank_values, reverse=True)[math.ceil(len(xs) / 10) - 1]
                top = [i for i, x in enumerate(rank_values) if x >= highest]
                rank = ranks([-x for x in rank_values])
                failing = [dict(name=pool[i]["name"], model_id=pool[i].get("model_id"),
                                discovery_score=xs[i], rank=rank[i], validation_primary=val[i])
                           for i in top if val[i] <= baseline]
                dst[metric] = dict(
                    n=len(pool), discovery=correlation(xs, [r["scores"][primary] for r in pool]),
                    transfer=correlation(xs, val),
                    validation=correlation([r["scores"][metric] for r in paired], val),
                    tied_entrants=sum(n for n in counts.values() if n > 1),
                    tied_pairs=sum(math.comb(n, 2) for n in counts.values()),
                    possible_pairs=math.comb(len(pool), 2), top_count=len(top), misleading=failing,
                )

    sensitivity = {}
    for (task, bank), count in probes.items():
        rows = [r for r in mutations if (r["task"], r["bank"]) == (task, bank)]
        panel = sensitivity[f"{task}_{bank}"] = dict(
            n=count, children_with_greedy_flips=sum(r["greedy_flips"] > 0 for r in rows),
            greedy_flips=sum(r["greedy_flips"] for r in rows), metrics={},
        )
        for metric in METRICS:
            if rows[0]["scores"][metric] is None:
                continue
            delta = [r["scores"][metric] - entries[task, bank, r["name"]]["scores"][metric] for r in rows]
            panel["metrics"][metric] = dict(
                up=sum(d > TOLERANCE for d in delta), down=sum(d < -TOLERANCE for d in delta),
                median_abs_delta=statistics.median(map(abs, delta)), max_abs_delta=max(map(abs, delta)),
            )
    search = panels["character"]["search"]
    changes = sensitivity["character_discovery"]["metrics"]
    eligible = [m for m in METRICS if search[m] and search[m]["transfer"]["spearman"] is not None
                and search[m]["transfer"]["spearman"] >= 0.20
                and (changes[m]["up"] + changes[m]["down"]) / 48 >= 0.75]
    if eligible:
        best = max(search[m]["transfer"]["spearman"] for m in eligible)
        shortlist = [m for m in eligible if best - search[m]["transfer"]["spearman"] <= 0.03]
        choice = min(shortlist, key=lambda m: (len(search[m]["misleading"]) / search[m]["top_count"],
                                               -search[m]["transfer"]["spearman"], METRICS.index(m)))
    else:
        shortlist = []
        choice = "target_log_probability"
    summary = dict(header, panels=panels, sensitivity=sensitivity, choice=choice, eligible=eligible,
                   shortlist=shortlist, fallback=not bool(eligible), primary_task="character",
                   plan_sha256=cohort["plan_sha256"])
    args.results.mkdir(parents=True, exist_ok=True)
    write_shared(args.results / "analysis.json", json_bytes(summary))
    with (args.results / "rankings.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["task", "metric", "cohort", "name", "model_id", "discovery_score",
                         "discovery_rank", "validation_score", "validation_primary", "position_primary"])
        for task, (primary, _) in TASKS.items():
            pool = sorted((r for (t, bank, _), r in entries.items() if t == task and bank == "discovery"),
                          key=lambda r: r["name"])
            for metric in METRICS:
                if pool[0]["scores"][metric] is None:
                    continue
                rank = ranks([-round(r["scores"][metric], 10) for r in pool])
                for r, position in zip(pool, rank, strict=True):
                    val = entries[task, "validation", r["name"]]["scores"]
                    probe = entries.get((task, "position_probe", r["name"]))
                    writer.writerow([task, metric, r["cohort"], r["name"], r.get("model_id"),
                                     r["scores"][metric], position, val[metric], val[primary],
                                     probe["scores"][primary] if probe else None])
    print(choice, eligible, shortlist)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("prepare")
    for name in ("engine", "converter", "phase72", "phase73", "output"):
        freeze.add_argument(name, type=Path)
    report = sub.add_parser("analyze")
    for name in ("output", "results"):
        report.add_argument(name, type=Path)
    args = parser.parse_args()
    (prepare if args.command == "prepare" else analyze)(args)


if __name__ == "__main__":
    main()
