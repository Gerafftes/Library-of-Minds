"""Freeze parents, select screening settings and summarize native R/S neighborhoods."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import median, quantiles
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from fitness_q import correlation, verified_archive
from generate_babel_reference import ADDRESS_BYTES, MAGIC
from train_frozen_core import (
    BATCH, ROOT, STEPS, configure_torch, json_bytes, preflight, sha256, tensor_inputs,
    train_arm, write_shared,
)

PLAN = ROOT / "docs/phase-7.4-landscape-plan.md"
SEEDS = (226, 7, 73)
GROUPS = ("untrained", "random_winner", "evolution", "map_elites", "frozen_core", "full_training")
TENSORS = ("token_embedding", "position_embedding", "attention", "feedforward",
           "layer_norm", "biases", "output_head")
SCREEN = ((1, 8), (17, 8), (108, 8), (512, 8), (1024, 8), (5414, 8),
          (108, 1), (108, 4), (108, 16), (108, 32), (1, 1), (5414, 32))
DISTANCES = ("hamming", "absolute_q8", "decoded_l2", "tensor_normalized_rms", "functional_distance")


def load(path):
    return json.loads(path.read_bytes())


def prepare(args):
    import numpy as np
    import torch

    evidence = ROOT / "docs/results"
    work = args.work
    models = work / "models"
    models.mkdir()
    members = []
    seen = set()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()

    def add(name, group, source, data, identity):
        assert data.startswith(MAGIC) and len(data) == len(MAGIC) + ADDRESS_BYTES + 32, name
        assert sha256(data[:-32]) == data[-32:].hex() == identity and identity not in seen, name
        write_shared(models / f"{name}.babel", data)
        seen.add(identity)
        members.append(dict(name=name, group=group, model_id=identity, source=source))

    q = evidence / "phase7-4/fitness-q"
    with verified_archive(q / "fitness-q-audit.zip", q / "SHA256SUMS") as archive:
        cohort = json.loads(archive.read("cohort.json"))
        records = {m["name"]: m for m in cohort["models"]}

        def q_parent(name, group):
            member = f"models/{name}.babel"
            add(name, group, f"fitness-q-audit.zip:{member}", archive.read(member),
                records[name]["model_id"])

        for seed in SEEDS:
            q_parent(f"random-architecture_aware-{seed}", "untrained")

        with verified_archive(args.phase73, evidence / "phase7-3/SHA256SUMS") as previous:
            selection = json.loads(previous.read("selected/selection.json"))
            assert selection == load(evidence / "phase7-3/independent-selection.json")
            for entry in selection["entrants"]:
                if (entry["benchmark"], entry["cohort"]) == ("character", "random_search"):
                    identity = entry["model_id"]
                    member = f"selected/character-{identity}.babel"
                    add(f"random-winner-{entry['cell']:02d}-{identity[:8]}", "random_winner",
                        f"{args.phase73.name}:{member}", previous.read(member), identity)

        for scope in ("full", "frozen", "output"):
            q_parent(f"evo-character-{scope}-absolute", "evolution")
        for name in sorted(name for name in records if name.startswith("map-character-")):
            q_parent(name, "map_elites")

        configure_torch()
        preflight()
        banks = [json.loads(subprocess.check_output([args.fitness_engine, "character-bank", split]))
                 for split in ("training", "discovery")]
        rows = [row for bank in banks for tag in bank["tags"] for row in tag["rows"]]
        assert len(rows) == len({row["prompt"] for row in rows}) == 1120
        inputs = tensor_inputs({"rows": rows})
        labels = torch.tensor([row["target"] for row in rows])
        for seed in SEEDS:
            name = f"reference-character-frozen-core-{seed}"
            path = work / "frozen_core_references" / str(seed)
            indices = np.random.default_rng(seed + 9000).integers(len(labels), size=(STEPS, BATCH))
            train_arm(path, "copy", seed, "frozen_core", inputs, labels, indices, dict(
                git_commit=commit, task_dataset_sha256=sha256(json_bytes(rows)),
                minibatches_sha256=sha256(indices.astype("<i8", copy=False).tobytes()),
            ), experiment="phase-7.4-landscape-frozen-core-character-reference")
            artifact = path / "model.babel"
            quant = json.loads(subprocess.check_output(
                [args.converter, "quantize", path / "model.safetensors", artifact]))
            initial = path / "initial.babel"
            subprocess.run([args.fitness_engine, "sample", "v1", str(seed), initial], check=True)
            initial_data, data = initial.read_bytes(), artifact.read_bytes()
            trained = load(path / "training.json")
            full = json.loads(archive.read(f"character_references/{seed}/training.json"))
            for key in ("seed_weight_hash", "initial_weight_hash", "steps", "batch_size",
                        "learning_rate", "task_dataset_sha256", "minibatches_sha256"):
                assert trained[key] == full[key], (seed, key)
            assert trained["trainable_count"] == 41216 and trained["frozen_before"] == trained["frozen_after"]
            checked = []
            for tensor in quant["tensors"]:
                if tensor["name"] in trained["frozen_before"]:
                    start = len(MAGIC) + tensor["offset"]
                    stop = start + tensor["elements"]
                    assert initial_data[start:stop] == data[start:stop], (seed, tensor["name"])
                    checked.append(tensor["name"])
            assert sorted(checked) == sorted(trained["frozen_before"])
            write_shared(path / "quantization.json", json_bytes(dict(
                quant, frozen_codes_verified=checked, initialization_q8_id=initial_data[-32:].hex())))
            add(name, "frozen_core", str(artifact.relative_to(work)), data, quant["model_id"])
        for seed in SEEDS:
            q_parent(f"reference-character-full-{seed}", "full_training")

    assert [member["group"] for member in members] == [group for group in GROUPS for _ in range(3)]
    write_shared(work / "cohort.json", json_bytes(dict(
        plan_commit="732e5bd", plan_sha256=sha256(PLAN.read_bytes()), git_commit=commit, models=members,
    )))


def rows_for(work, stage):
    cohort_file = work / "cohort.json"
    cohort = load(cohort_file)
    assert sha256(PLAN.read_bytes()) == cohort["plan_sha256"]
    raw = (work / f"{stage}.jsonl").read_text().splitlines()
    header, *records = map(json.loads, raw)
    assert header["type"] == "header" and header["stage"] == stage
    assert header["version"] == "phase-7.4-landscape-v1"
    assert header["cohort_sha256"] == sha256(cohort_file.read_bytes())
    assert [header[k] for k in ("discovery_rows", "validation_rows", "atlas_rows")] == [96, 256, 48]
    if stage == "main":
        assert header["selection_sha256"] == sha256((work / "selected.json").read_bytes())
    parents = {r["parent"]: r for r in records if r["type"] == "parent"}
    assert len(parents) == len(cohort["models"]) == 18
    assert all(parents[m["name"]]["parent_id"] == m["model_id"] for m in cohort["models"])
    children = [r for r in records if r["type"] == "child"]
    children.sort(key=lambda r: (r["phase"], r["parent_slot"], json.dumps(r["settings"], sort_keys=True)))
    want = {"screen": 1728} if stage == "screen" else {
        "confirmation": 2268, "tensor": 1134, "slice": 294,
    }
    assert Counter(r["phase"] for r in children) == want, stage
    for r in children:
        parent = parents[r["parent"]]
        assert r["parent_id"] == parent["parent_id"] and r["group"] == parent["group"]
        child, root = r["observation"], parent["observation"]
        for bank, size in (("discovery", 96), ("validation", 256)):
            before, after = root[bank]["outputs"], child[bank]["outputs"]
            assert len(before) == len(after) == size
            flips = sum(a != b for a, b in zip(before, after, strict=True))
            if bank == "discovery":
                assert r["discovery_flips"] == flips
            else:
                assert r["functional_distance"] == flips / size
            for metric in ("combined", "raw_exact", "correct_reactions"):
                r[f"delta_{bank}_{metric}"] = child[bank][metric] - root[bank][metric]
        atlas = child["atlas"]
        bin_for = lambda value: sum(value >= edge / 10 for edge in range(1, 10))
        assert atlas["cell"] == 10 * bin_for(atlas["correct_reactions"]) + bin_for(atlas["diversity"])
        r["atlas_changed"] = atlas["cell"] != root["atlas"]["cell"]
        r["delta_input_sensitivity"] = atlas["input_sensitivity"] - root["atlas"]["input_sensitivity"]
        d = r["distance"]
        assert 0 <= d["hamming"] <= d["absolute_q8"] <= 255 * d["hamming"]
        assert r["inference_reused"] == (d["hamming"] == 0) == (r["child_id"] == r["parent_id"])
        s = r["settings"]
        if r["phase"] == "screen":
            assert (s["count"], s["strength"]) in SCREEN and d["hamming"] == s["count"]
        if r["phase"] == "confirmation":
            if s["mode"] == "normalized":
                residual = d["tensor_normalized_rms"] / s["target_norm"] - 1
                assert abs(residual - s["relative_residual"]) < 1e-12
                assert s["norm_matched"] == (abs(residual) <= 0.02)
                assert d["hamming"] <= s["requested_sites"]
            else:
                assert d["hamming"] == s["requested_sites"]
        if r["phase"] == "slice" and s["x"] == s["y"] == 0:
            assert d["hamming"] == 0
    return header, parents, children


def signs(values, tolerance):
    count = Counter("improved" if x > tolerance else "degraded" if x < -tolerance else "neutral" for x in values)
    return {name: count[name] for name in ("improved", "degraded", "neutral")}


def select(args):
    _, _, rows = rows_for(args.work, "screen")
    totals = {}
    for count, strength in SCREEN:
        trials = [r for r in rows if r["group"] in GROUPS[:4]
                  and (r["settings"]["count"], r["settings"]["strength"]) == (count, strength)]
        assert len(trials) == 12 * 8
        totals[count, strength] = dict(signs((r["delta_validation_raw_exact"] for r in trials), 0),
                                       atlas_changes=sum(r["atlas_changed"] for r in trials))
    middle = ((108, 4), (108, 8), (108, 16), (512, 8))
    jump = ((1024, 8), (5414, 8), (5414, 32))

    def key(candidate, exploring):
        r = totals[candidate]
        accuracy = (-r["improved"], r["degraded"])
        atlas = (-r["atlas_changes"],)
        return (atlas + accuracy if exploring else accuracy + atlas) + candidate

    selected = {role: dict(count=setting[0], strength=setting[1]) for role, setting in (
        ("local", (17, 8)), ("intermediate", min(middle, key=lambda x: key(x, False))),
        ("jump", min(jump, key=lambda x: key(x, True))),
    )}
    write_shared(args.work / "selected.json", json_bytes(dict(
        selected, screen_sha256=sha256((args.work / "screen.jsonl").read_bytes()),
        screen_counts=[dict(count=k, strength=s, **totals[k, s]) for k, s in SCREEN],
    )))
    print(json.dumps(selected), flush=True)


def distribution(values):
    values = list(values)
    quartiles = quantiles(values, n=4, method="inclusive") if len(values) > 1 else values * 3
    return dict(min=min(values), q1=quartiles[0], median=median(values), q3=quartiles[-1], max=max(values))


def aggregate(rows):
    delta = [r["delta_discovery_combined"] for r in rows]
    exact = [r["delta_validation_raw_exact"] for r in rows]
    audited = [r for r in rows if r["audit"] is not None]
    pairs = [r["settings"] for r in rows if "norm_matched" in r["settings"]]
    return dict(
        n=len(rows), parents=len({r["parent"] for r in rows}),
        discovery=signs(delta, 1e-10), discovery_practical=signs(delta, 1e-4),
        validation_fitness=signs((r["delta_validation_combined"] for r in rows), 1e-10),
        validation_exact=signs(exact, 0), validation_exact_delta=distribution(exact),
        discovery_delta=distribution(delta),
        validation_final_exact=distribution(r["observation"]["validation"]["raw_exact"] for r in rows),
        atlas_changes=sum(r["atlas_changed"] for r in rows),
        input_sensitivity_delta=distribution(r["delta_input_sensitivity"] for r in rows),
        any_output_change=sum(r["functional_distance"] > 0 for r in rows),
        majority_output_change=sum(r["functional_distance"] >= 0.5 for r in rows),
        positive_discovery_and_validation=sum(d > 1e-10 and v > 0 for d, v in zip(delta, exact)),
        distances={key: distribution(r["functional_distance"] if key == "functional_distance" else r["distance"][key]
                                    for r in rows) for key in DISTANCES},
        clipping=dict(rows=sum(r["audit"]["clipped_sites"] > 0 for r in audited),
                      sites=sum(r["audit"]["clipped_sites"] for r in audited),
                      reflected=sum(r["audit"]["reflected_sites"] for r in audited),
                      rounded=sum(r["audit"]["rounded_sites"] for r in audited),
                      rounded_to_zero=sum(r["audit"]["rounded_to_zero"] for r in audited),
                      requested_q8_l1=sum(r["audit"]["requested_q8_l1"] for r in audited),
                      realized_q8_l1=sum(r["distance"]["absolute_q8"] for r in audited)),
        norm_match=None if not pairs else dict(
            matched=sum(s["norm_matched"] for s in pairs), total=len(pairs),
            residual=distribution(abs(s["relative_residual"]) for s in pairs)),
    )


def grouped(rows, key):
    buckets = defaultdict(list)
    for row in rows:
        buckets[key(row)].append(row)
    return {name: aggregate(data) for name, data in buckets.items()}


def paired_regimes(rows):
    pair_key = lambda r: (r["parent_id"], r["settings"]["seed"])
    baseline = {pair_key(r): r for r in rows if r["settings"]["scope"] == "full_model"}
    pairs = defaultdict(list)
    for r in rows:
        dims = r["settings"]
        if dims["scope"] != "full_model" and dims.get("norm_matched", True):
            reference = baseline[pair_key(r)]
            assert dims["target_norm"] == reference["distance"]["tensor_normalized_rms"]
            pairs["/".join(dims[k] for k in ("role", "scope", "mode"))].append((r, reference))
    return {key: dict(
        n=len(pair), raw_exact=distribution(r["delta_validation_raw_exact"] -
                                            full["delta_validation_raw_exact"] for r, full in pair),
        cell_change=signs((int(r["atlas_changed"]) - int(full["atlas_changed"])
                           for r, full in pair), 0),
        relative_distance=distribution(r["distance"]["tensor_normalized_rms"] /
                                       full["distance"]["tensor_normalized_rms"]
                                       for r, full in pair),
    ) for key, pair in pairs.items()}


def archive(work, output):
    paths = [work / p for p in ("cohort.json", "screen.jsonl", "selected.json", "main.jsonl")]
    for directory in ("models", "frozen_core_references"):
        paths.extend(p for p in (work / directory).rglob("*") if p.is_file())
    name = output / "landscape-audit.zip"
    with ZipFile(name, "w") as bundle:
        for path in sorted(paths):
            member = ZipInfo(path.relative_to(work).as_posix())
            member.external_attr = 0o100644 << 16
            bundle.writestr(member, path.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=6)
    with ZipFile(name) as bundle:
        assert bundle.testzip() is None
        assert set(bundle.namelist()) == {p.relative_to(work).as_posix() for p in paths}
    checksums = [p for p in sorted(output.iterdir()) if p.is_file() and p.name != "SHA256SUMS"]
    (output / "SHA256SUMS").write_text("".join(f"{sha256(p.read_bytes())}  {p.name}\n" for p in checksums))


def analyze(args):
    screen_header, roots, screen = rows_for(args.work, "screen")
    main_header, again, main = rows_for(args.work, "main")
    assert roots == again
    selection = load(args.work / "selected.json")
    assert selection["screen_sha256"] == sha256((args.work / "screen.jsonl").read_bytes())
    confirmation = [r for r in main if r["phase"] == "confirmation"]
    layers = [r for r in main if r["phase"] == "tensor"]
    cut = [r for r in main if r["phase"] == "slice"]
    gradient_free = lambda rows: [r for r in rows if r["group"] in GROUPS[:4]]
    screen_key = lambda r: f"{r['settings']['count']}x{r['settings']['strength']}"
    confirm_key = lambda r: "/".join(r["settings"][k] for k in ("role", "scope", "mode"))
    layer_key = lambda r: "/".join(r["settings"][k] for k in ("tensor_group", "operator"))
    correlations = {}
    for group in ("all", *GROUPS):
        subset = [r for r in screen if group == "all" or r["group"] == group]
        correlations[group] = {}
        for key in DISTANCES:
            x = [r[key] if key == "functional_distance" else r["distance"][key] for r in subset]
            correlations[group][key] = {
                name: correlation(x, values)
                for metric in ("delta_discovery_combined", "delta_validation_raw_exact")
                for name, values in ((metric, [r[metric] for r in subset]),
                                     ("abs_" + metric, [abs(r[metric]) for r in subset]))
            }
    summary = dict(
        header=screen_header, main_header=main_header, selection=selection,
        rows_by_phase=Counter(r["phase"] for r in screen + main),
        inference_logits=(sum(not r["inference_reused"] for r in screen + main) + 2 * len(roots)) * 400,
        reused_rows=sum(r["inference_reused"] for r in screen + main),
        baselines={name: {k: v for k, v in r.items() if k != "observation"} | {
            "validation_exact": r["observation"]["validation"]["raw_exact"],
            "discovery": r["observation"]["discovery"]["combined"],
            "atlas_cell": r["observation"]["atlas"]["cell"],
        } for name, r in roots.items()},
        screen_groups=grouped(screen, lambda r: r["group"]),
        screen_parents=grouped(screen, lambda r: r["parent"]),
        screen_by_scale=grouped(screen, lambda r: r["group"] + "/" + screen_key(r)),
        screen_gradient_free=grouped(gradient_free(screen), screen_key),
        confirmation=grouped(confirmation, lambda r: r["group"] + "/" + confirm_key(r)),
        confirmation_gradient_free=grouped(gradient_free(confirmation), confirm_key),
        paired_mask_comparisons=paired_regimes(gradient_free(confirmation)),
        tensors=grouped(layers, lambda r: r["group"] + "/" + layer_key(r)),
        tensor_trained=grouped([r for r in layers if r["group"] in GROUPS[4:]], layer_key),
        tensor_untrained=grouped([r for r in layers if r["group"] == "untrained"], layer_key),
        screen_correlations=correlations,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    write_shared(args.output / "summary.json", json_bytes(summary))
    flat = []
    for row in screen + main:
        flat.append({k: row[k] for k in ("phase", "parent", "parent_id", "group", "child_id",
                    "functional_distance", "discovery_flips", "atlas_changed", "inference_reused")}
                    | {"atlas_from": roots[row["parent"]]["observation"]["atlas"]["cell"],
                       "atlas_to": row["observation"]["atlas"]["cell"]}
                    | {k: v for k, v in row.items() if k.startswith("delta_")}
                    | row["distance"] | row["settings"] | (row["audit"] or {}))
    fields = list(dict.fromkeys(key for row in flat for key in row))
    with (args.output / "observations.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(flat)
    from landscape_rs_plots import plot
    plot(args.output, GROUPS, TENSORS, summary, screen, cut)
    archive(args.work, args.output)
    print(f"Verified {len(roots)} parents and {len(screen) + len(main)} measured perturbations.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    setup = sub.add_parser("prepare")
    for name in ("fitness_engine", "converter", "phase73", "work"):
        setup.add_argument(name, type=Path)
    screen = sub.add_parser("select")
    screen.add_argument("work", type=Path)
    report = sub.add_parser("analyze")
    for name in ("work", "output"):
        report.add_argument(name, type=Path)
    args = parser.parse_args()
    {"prepare": prepare, "select": select, "analyze": analyze}[args.command](args)


if __name__ == "__main__":
    main()
