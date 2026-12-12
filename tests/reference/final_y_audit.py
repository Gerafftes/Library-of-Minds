"""Audit Y's paired budgets, model exports, seals and reserved tag-level decisions."""

import csv
import itertools
import json
from math import isclose, log, sqrt
from pathlib import Path
from statistics import mean

import numpy as np

from atlas_x_audit import parent_index
from generate_babel_reference import MAGIC, ADDRESS_BYTES, quantize, scale_for
from model import create_model
from recovery_t import q8
from train_frozen_core import ROOT, sha256

VERSION = "phase-7.4-final-y-v1"
TASKS = ("character", "retrieval")
SCOPES = ("full_model", "frozen_core", "output_only")
ARMS = ("random", "standard", "multi", "map", "map_i50", "fp32", "latent_q8", "projected_q8")
ES = ARMS[-3:]
SEEDS = (226, 7, 73, 733, 7333, 73333)
DISCOVERY, VALIDATION, POP = 144, 3072, 32
CUTS = (("main", 661, 98256), ("extended", 1618, 239136))
WORK = ("head_readouts", "transformer_paths", "transformer_token_steps", "processed_prompt_bytes", "avoided_prefix_steps")
EVIDENCE = ROOT / "docs/results/phase7-4"
PLAN = ROOT / "docs/phase-7.4-final-plan.md"
PROTOCOL = ROOT / "docs/phase-7.4-benchmark.md"
PREFLIGHT = EVIDENCE / "preflight.json"
COMMITMENTS = EVIDENCE / "held-out-sha256.json"


def load(path):
    return json.loads(path.read_bytes())


def write_rows(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def measured(assessment, benchmark, n):
    result = assessment["result"]
    tags = result["tag_primary"]
    assert len(tags) == n and all(0 <= v <= 1 for v in tags)
    stats = result["metrics"]
    rates = {field: value["correct"] / value["total"] if value else None for field, value in stats.items()}
    for metric in stats.values():
        if metric is not None:
            assert 0 <= metric["correct"] <= metric["total"]
    primary = rates["raw_exact" if benchmark == "character" else "order_invariant_exact"]
    assert isclose(mean(tags), primary, abs_tol=1e-14)
    rate = "raw_exact" if benchmark == "character" else "order_invariant_exact"
    assert stats[rate]["total"] == n * (4 if benchmark == "character" else 12)
    return primary, rates


def gate(benchmark, tags, mean_primary, rules):
    baseline = rules[f"{benchmark}_baseline"]
    margin = rules["minimum_gain"]
    radius = sqrt(log(1 / rules["per_test_alpha"]) / (2 * tags))
    lower = max(0.0, mean_primary - radius)
    return lower, lower > baseline + margin


def audit_recipe(data, method, key):
    trace = data["trace"]
    assert len(trace) == CUTS[-1][1] and trace[0]["origin"] == "root" and trace[0]["id"] == data["root_id"]
    assert all(0 <= e["combined"] <= 1 and 0 <= e["primary"] <= 1 and 0 <= e["cell"] < 100 for e in trace)
    assert all((e["vector_sha256"] is not None) == (method == "fp32") for e in trace)
    if method in ES:
        assert data["es_seed"] == 1_000_000 + key
        assert len(data["batches"]) == (len(trace) - 1) // (POP + 1)
        for i, batch in enumerate(data["batches"]):
            proposal = trace[1 + i * (POP + 1):1 + (i + 1) * (POP + 1)]
            assert batch["iteration"] == i and batch["evaluations"] == POP
            assert all(e["origin"] == "perturbation" and e["seed"] is not None for e in proposal[:POP])
            assert proposal[-1]["origin"] == "center" and proposal[-1]["seed"] is None
        return
    assert data["es_seed"] is None and not data["batches"]
    seen = {trace[0]["id"]}
    phase = parent_index(key ^ 0x494D4D49, 0, 20)
    for ordinal, event in enumerate(trace[1:], 1):
        assert event["seed"] == (key + ordinal * 0x9E3779B9) % 2**32
        newcomer = ordinal < 8 or method == "random" or (
            method == "map_i50" and ((ordinal - 8) * 13 + phase) % 20 < 10)
        if newcomer:
            assert event["origin"] == "newcomer" and event["parent"] is None
        else:
            roll = parent_index(key ^ 0x4D554C54, ordinal, 10)
            expected = "jump" if roll == 9 else "medium" if roll >= 6 else "local"
            assert event["origin"] == (expected if method == "multi" else "local")
            assert event["parent"] in seen
        seen.add(event["id"])


def verify_export(method, export, event, root, scope, scales):
    raw = q8(export.read_bytes(), event["id"])
    if scope == "output_only":
        assert raw[:-16640] == root[:-16640]
    if scope == "frozen_core":
        assert raw[24576:-16640] == root[24576:-16640]
    if method == "fp32":
        data = export.with_suffix(".f32le").read_bytes()
        assert sha256(data) == event["vector_sha256"]
        vector = np.frombuffer(data, dtype="<f4")
        assert vector.size == ADDRESS_BYTES and np.isfinite(vector).all()
        ranked = np.rint(vector / scales).clip(-128, 127).astype(np.int8)
        assert ranked.tobytes() == raw
    return sha256(export.read_bytes())


def sum_cost(previous, current, key):
    return previous.get(key, 0) + current[key]


def audit_runs(work):
    rules = load(PREFLIGHT)["rules"]
    model = create_model(0)
    scales = np.concatenate([np.full(p.numel(), scale_for(k), dtype=np.float32) for k, p in model.named_parameters()])
    roots = {seed: quantize(seed)[0] for seed in SEEDS}
    envelope = {task: load(work / f"runs/{task}-output_only-226/complete.json")["trunk_setup_once"] for task in TASKS}
    for task, scope, seed in itertools.product(TASKS, SCOPES, SEEDS):
        stratum = f"{task}-{scope}-{seed}"
        folder = work / "runs" / stratum
        header = load(folder / "complete.json")
        key = 91000 + 16 * seed + (task == "retrieval")
        root = roots[seed]
        assert header["version"] == VERSION and header["arm_count"] == len(ARMS)
        assert header["candidates_per_arm"] == CUTS[-1][1]
        assert q8((folder / "root.babel").read_bytes(), header["root_id"]) == root
        assert header["root_id"] == sha256(MAGIC + root)
        warm = perturbations = None
        for method in ARMS:
            data = load(folder / f"{method}.json")
            assert (data["benchmark"], data["scope"], data["seed"], data["method"]) == (task, scope, seed, method)
            assert data["root_id"] == header["root_id"] and data["search_seed"] == key
            audit_recipe(data, method, key)
            if method in ES:
                seeds = [e["seed"] for e in data["trace"] if e["origin"] == "perturbation"]
                perturbations = seeds if perturbations is None else perturbations
                assert seeds == perturbations
            else:
                first = [e["id"] for e in data["trace"][:8]]
                warm = first if warm is None else warm
                assert first == warm
            values = {}
            validation_work = {}
            validation_bytes = validation_seconds = 0
            for round_, (tier, candidates, budget) in enumerate(CUTS, 1):
                shot = data["snapshots"][round_-1]
                trace = data["trace"][:candidates]
                assert (shot["tier"], shot["candidates"]) == (tier, candidates)
                assert shot["discovery_logits"] == candidates * DISCOVERY
                assert shot["discovery_logits"] + round_ * VALIDATION == budget
                assert shot["unique_q8"] == len({e["id"] for e in trace})
                assert shot["unique_fp32"] == (len({e["vector_sha256"] for e in trace}) if method == "fp32" else 0)
                assert shot["occupied"] == len({e["cell"] for e in trace})
                best = min(trace, key=lambda e: (-e["combined"], e["id"]))
                assert best["id"] == shot["model_id"] and best["cell"] == shot["discovery"]["legacy"]["cell"]
                assert best["combined"] == shot["discovery"]["combined"]
                assert best["primary"] == shot["discovery"]["primary"]
                reuse, actual = shot["reuse"], shot["actual"]
                assert reuse["q8_profiles"] == sum(t["hit_q8"] for t in trace)
                assert reuse["q8_legacy_profiles"] == sum(t["hit_legacy"] for t in trace)
                assert actual["head_readouts"] == DISCOVERY * (candidates - reuse["q8_profiles"]) - 48 * reuse["q8_legacy_profiles"]
                assert actual["head_readouts"] + reuse["avoided_head_readouts"] == shot["discovery_logits"]
                for observed, avoided in (("transformer_paths", "avoided_transformer_paths"),
                                          ("transformer_token_steps", "avoided_transformer_tokens")):
                    assert actual[observed] + reuse[avoided] == candidates * envelope[task][observed]
                assert actual["processed_prompt_bytes"] == actual["transformer_token_steps"]
                export = folder / f"{method}-{tier}.babel"
                digest = verify_export(method, export, best, root, scope, scales)
                tested = load(export.with_suffix(".validation.json"))
                assert (tested["model_id"], tested["tier"], tested["address_sha256"]) == (shot["model_id"], tier, digest)
                observation = tested["assessment"]
                assert observation["work"]["head_readouts"] == VALIDATION
                tags = 768 if task == "character" else 64
                primary, rates = measured(observation, task, tags)
                lower, passes = gate(task, tags, primary, rules)
                validation_work = {field: sum_cost(validation_work, observation["work"], field) for field in WORK}
                validation_seconds += tested["seconds"]
                validation_bytes += observation["prompt_bytes"]
                values[tier] = dict(
                    benchmark=task, scope=scope, seed=seed, method=method, tier=tier, budget=budget,
                    candidates=candidates, discovery_logits=shot["discovery_logits"], validation_logits=VALIDATION*round_,
                    primary=primary, validation_lower=lower, validation_target_reached=passes,
                    validation_combined=observation["combined"], n_public_tags=tags, **rates,
                    discovery_combined=shot["discovery"]["combined"],
                    discovery_primary=shot["discovery"]["primary"], occupied=shot["occupied"], qd=shot["qd"],
                    mean_elite_quality=shot["mean_elite_quality"], model_id=best["id"], address_sha256=digest,
                    archive_member=f"runs/{stratum}/{export.name}",
                    unique_q8=shot["unique_q8"], unique_fp32=shot["unique_fp32"],
                    discovery_prompt_bytes=shot["discovery_prompt_bytes"], validation_prompt_bytes=validation_bytes,
                    search_active_seconds=shot["active_seconds"], validation_active_seconds=validation_seconds,
                    search_accounted_workspace_bytes=shot["accounted_workspace_bytes"],
                    validation_workspace_bytes=observation["workspace_bytes"], **shot["timing"], **reuse,
                    **{f"shared_trunk_setup_{field}": header["trunk_setup_once"][field] for field in WORK},
                    **{f"discovery_{field}": actual[field] for field in WORK},
                    **{f"validation_{field}": validation_work[field] for field in WORK},
                )
            yield from values.values()


def audit_heldout(work, manifest_path):
    manifest = load(manifest_path)
    expected = manifest["commitments"]["banks"]
    slots = {slot["name"]: slot for slot in manifest["slots"]}
    rules = manifest["rules"]
    assert len(slots) == 56 and len(expected) == 14
    receipt = load(work / "exposure.json")
    digest = sha256(manifest_path.read_bytes())
    assert receipt["manifest_sha256"] == digest
    records, measurements, pairs = [], [], []
    for bank in expected:
        task, condition = (bank[k] for k in ("benchmark", "condition"))
        row = load(work / f"heldout/{task}-{condition}.json")
        assert row["manifest_sha256"] == digest and row["bank_sha256"] == bank["sha256"]
        assert (row["benchmark"], row["condition"], row["tags"], row["rows"]) == (task, condition, 1024, bank["rows"])
        physical = {field: 0 for field in WORK}
        for identity, tested in row["unique"].items():
            obs = tested["assessment"]
            primary, rates = measured(obs, task, 1024)
            low, passes = gate(task, 1024, primary, rules)
            assert isclose(low, tested["lower_bound"], abs_tol=2e-14)
            assert passes == tested["qualifies"] and obs["combined"] is None
            assert obs["work"]["head_readouts"] == row["rows"]
            for key in WORK:
                physical[key] += obs["work"][key]
        assert physical == row["physical"]
        ids = {x["slot"]: x["id"] for x in row["slots"]}
        assert ids == {k: v["id"] for k, v in slots.items() if v["benchmark"] == task}
        assert set(ids.values()) == set(row["unique"])
        for label, identity in ids.items():
            tested = row["unique"][identity]
            primary, rates = measured(tested["assessment"], task, 1024)
            slot = slots[label]
            records.append(dict(
                benchmark=task, slot=label, role=slot["role"], method=slot["method"], scope=slot["scope"],
                model_id=identity, condition=condition, tags=1024, logical_logits=row["rows"],
                bank_sha256=bank["sha256"], primary=primary, primary_lower=tested["lower_bound"],
                passes=tested["qualifies"], **rates,
            ))
            if slot["role"] == "untrained_search" and slot["method"] != "random":
                comparator = f'{task}-random-{slot["scope"]}'
                before = row["unique"][ids[comparator]]["assessment"]["result"]["tag_primary"]
                after = tested["assessment"]["result"]["tag_primary"]
                gains = np.asarray(after) - np.asarray(before)
                average = float(gains.mean())
                radius = sqrt(2 * log(2 / 0.05) / len(gains))
                pairs.append(dict(
                    benchmark=task, condition=condition, slot=label, comparator=comparator, tags=len(gains),
                    mean_difference=average, median_difference=float(np.median(gains)),
                    min_difference=float(gains.min()), max_difference=float(gains.max()),
                    standard_deviation=float(np.std(gains, ddof=1)),
                    descriptive_95_lower=max(-1.0, average - radius), descriptive_95_upper=min(1.0, average + radius),
                ))
        measurements.append(dict(benchmark=task, condition=condition, slots=len(ids), unique_models=len(row["unique"]),
                                 logical_logits=len(ids)*row["rows"], seconds=row["active_seconds"], **physical))
    assert len(records) == rules["model_bank_tests"] == 392
    return receipt, records, measurements, pairs
