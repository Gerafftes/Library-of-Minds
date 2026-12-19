"""Verify U/V experiment artifacts and summarize public transformer ES results."""

import argparse
from collections import Counter
import csv
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, median
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from es_transformer import MODES, PLAN, RECIPES, STAGES, VERSION, audit_es, load, pilot_selection, rows
from fitness_q import verified_archive
from generate_babel_reference import ADDRESS_BYTES, MAGIC, scale_for
from generate_weight_reference import below, draws, structured_address
from model import create_model
from recovery_t import q8
from train_frozen_core import ROOT, json_bytes, sha256, write_shared

EVIDENCE = ROOT / "docs/results/phase7-4"
BASELINES = ("random_search", "standard_evolution")
SEEDS = (226, 7, 73)


def verify_inputs(work, parameters):
    source = load(work / "sources.json")
    assert source["plan_sha256"] == sha256(PLAN.read_bytes())
    starts_file = work / "starts.json"
    assert source["recovery_manifest_sha256"] == sha256(starts_file.read_bytes())
    assert starts_file.read_bytes() == (EVIDENCE / "recovery/starts.json").read_bytes()
    starts = load(starts_file)
    roots = {stage: {} for stage in STAGES}
    domain = np.arange(ADDRESS_BYTES)
    head_frozen = domain < ADDRESS_BYTES - 16640
    directory = EVIDENCE / "fitness-q"
    with verified_archive(directory / "fitness-q-audit.zip", directory / "SHA256SUMS") as archive:
        for seed in SEEDS:
            data = archive.read(f"models/reference-character-full-{seed}.babel")
            raw = q8(data, source["trained_reference_ids"][str(seed)])
            root = raw[:ADDRESS_BYTES - 16640] + bytes(16640)
            roots["head"][f"head-{seed}"] = (root, head_frozen, 770600 + seed)
    directory = EVIDENCE / "recovery"
    recovery_frozen = ~np.isin(domain, starts["mask_indices"])
    with verified_archive(directory / "recovery-audit.zip", directory / "SHA256SUMS") as archive:
        for start in starts["starts"]:
            raw = q8(archive.read(start["address_file"]), start["model_id"])
            roots["recovery"][start["name"]] = (raw, recovery_frozen, start["search_seed"])
        header, *original = map(json.loads, archive.read("recovery.jsonl").splitlines())
        assert header["starts_sha256"] == source["recovery_manifest_sha256"]
    for seed in SEEDS:
        raw = structured_address("architecture_aware", seed, parameters)
        roots["untrained"][f"untrained-{seed}"] = (raw, domain < 0, 772600 + seed)
    return roots, original


def audit_endpoint(work, run, root, scales):
    start, frozen, seed = root
    assert run["root_id"] == sha256(MAGIC + start)
    assert run["config"]["seed"] == seed
    frozen_codes = np.frombuffer(start, dtype=np.int8)[frozen]
    frozen_values = frozen_codes.astype(np.float32) * scales[frozen]
    stem = f'{run["stage"]}-{run["root"]}-{run["mode"]}'
    for suffix, vector_suffix, key in (
        ("", "-best", "incumbent_q8_id"), ("-center", "-center", "final_center_q8_id"),
    ):
        address = f"models/{stem}{suffix}.babel"
        vector = f"models/{stem}{vector_suffix}.f32le"
        raw = q8((work / address).read_bytes(), run[key])
        values = np.frombuffer((work / vector).read_bytes(), dtype="<f4")
        codes = np.frombuffer(raw, dtype=np.int8)
        assert values.size == ADDRESS_BYTES and np.isfinite(values).all()
        assert np.array_equal(np.rint(values / scales).clip(-128, 127).astype(np.int8), codes)
        assert np.array_equal(values[frozen], frozen_values)
        if suffix == "-center" and run["mode"] == "projected_q8":
            assert np.array_equal(values, codes.astype(np.float32) * scales)
    assert run["curve"][0]["q8_id"] == run["root_id"]
    if run["mode"] == "projected_q8":
        assert run["final_center_validation"]["fp32"] == run["final_center_validation"]["q8"]


def audit_baselines(work, runs, untrained):
    baselines = rows(work / "baselines-untrained.jsonl")
    by_root = {r["root"]: r for r in untrained if r["mode"] == "fp32"}
    expected = {(root, method) for root in by_root for method in BASELINES}
    assert len(baselines) == len(expected) and {(r["root"], r["method"]) for r in baselines} == expected
    common = {}
    for r in sorted(baselines, key=lambda x: (x["root"], x["method"])):
        es = by_root[r["root"]]
        checks = [p["evaluations"] for p in es["curve"]]
        assert (r["type"], r["version"], r["stage"]) == ("baseline", VERSION, "untrained")
        assert [p["evaluations"] for p in r["curve"]] == checks
        assert r["root_id"] == es["root_id"] and r["search_seed"] == es["config"]["seed"]
        assert r["evaluations"] == es["evaluations"] == len(r["trace"])
        assert r["optimization_logits"] == es["optimization_logits"] and r["validation_logits"] == 512 * len(checks)
        assert common.setdefault(r["root"], r["trace"][:8]) == r["trace"][:8]
        best, population, scores = r["root_id"], [], {}
        for i, item in enumerate(r["trace"]):
            assert item["ordinal"] == i + 1
            identity, origin = item["id"], item["origin"]
            seed = (r["search_seed"] + i * 0x9E3779B9) % 2**32
            if i == 0:
                assert identity == r["root_id"] and origin == {"kind": "untrained_root"}
            elif i < 8 or r["method"] == "random_search":
                assert origin == {"kind": "sample", "seed": seed}
            else:
                key = ((r["search_seed"] << 32) | i) ^ 0x4D41502D5041524E
                stream = draws((key - 0x9E3779B97F4A7C15) % 2**64)
                assert origin["parent_id"] == population[below(stream, len(population))]
                assert (origin["kind"], origin["seed"]) == ("mutation", seed)
                assert len(origin["changes"]) <= 17
            scores[identity] = (-item["score"]["combined"], identity)
            best = min((best, identity), key=scores.__getitem__)
            population = sorted(set(population + [identity]), key=scores.__getitem__)[:8]
            assert item["incumbent_id"] == best
        assert r["incumbent_q8_id"] == best
        q8((work / f'models/untrained-{r["root"]}-{r["method"]}.babel').read_bytes(), best)
        for point in r["curve"]:
            index = point["evaluations"]
            assert point["logits"] == index * 96 and point["q8_id"] == r["trace"][index - 1]["incumbent_id"]
            runs.append(curve_row("untrained", "untrained", r["root"], r["method"], "baseline", point))


def curve_row(stage, group, root, method, source, point):
    return dict(stage=stage, group=group, root=root, method=method, source=source,
                evaluations=point["evaluations"], logits=point["logits"], q8_id=point["q8_id"],
                q8_raw_exact=point["validation"]["q8"]["raw_exact"],
                q8_combined=point["validation"]["q8"]["combined"],
                fp32_raw_exact=point["validation"].get("fp32", {}).get("raw_exact"),
                fp32_combined=point["validation"].get("fp32", {}).get("combined"))


def audit_t(work, runs, original):
    costs = sorted({r["evaluations"] for r in runs if r["stage"] == "recovery"})
    assert len({(r["start"], r["method"]) for r in original}) == len(original) == 32
    matched = {(r["start"], r["method"], r["evaluations"]): r
               for r in rows(work / "matched-recovery.jsonl")}
    receipt = load(work / "t-matched.json")
    assert len(receipt) == len(matched) == len(costs) * len(original)
    for row in receipt:
        value = matched[(row["start"], row["method"], row["evaluations"])]
        assert value["q8_id"] == row["model_id"] and value["group"] == row["group"]
    original_by_id = {}
    for r in original:
        for p in r["curve"]:
            original_score = {k: p["validation"][k] for k in ("combined", "raw_exact")}
            original_by_id[p["model_id"]] = original_score
            point = dict(evaluations=p["candidates"], logits=p["optimization_logits"],
                         q8_id=p["model_id"], validation={"q8": original_score})
            runs.append(curve_row("recovery", r["severity"], r["start"], r["method"], "original_t", point))
    for r in original:
        for cost in costs:
            readout = matched.pop((r["start"], r["method"], cost))
            assert readout["type"] == "t_matched" and readout["validation_logits"] == 512
            assert readout["group"] == r["severity"] and readout["logits"] == cost * 96
            address = readout["q8_id"]
            assert address == r["trace"][cost - 1]["incumbent_id"]
            if reference := original_by_id.get(address):
                assert readout["q8"]["raw_exact"] == reference["raw_exact"]
                assert isclose(readout["q8"]["combined"], reference["combined"], abs_tol=1e-14)
            point = dict(readout, validation={"q8": readout["q8"]})
            runs.append(curve_row("recovery", r["severity"], r["start"], r["method"], "matched_t", point))
    assert not matched


def quant_totals(steps, field, index=None):
    total = Counter()
    for step in steps:
        values = step[field]
        if values:
            for value in (values if index is None else values[index:index + 1]):
                total.update(value)
    return total


def ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def quantization(steps, population, index=None):
    samples = len(steps) * population
    candidate = quant_totals(steps, "candidate_tensors", index)
    proposed = quant_totals(steps, "proposed_update", index)
    installed = quant_totals(steps, "installed_update", index)
    coordinates = candidate["coordinates"]
    return dict(
        iterations=len(steps), proposals=samples,
        candidate_coordinates=coordinates, candidate_fp_changes_per_proposal=ratio(candidate["fp_changed"], samples),
        candidate_q8_changes_per_proposal=ratio(candidate["q8_changed"], samples),
        candidate_clip_count=candidate["clipped"], candidate_clip_fraction=ratio(candidate["clipped"], coordinates),
        candidate_quantization_rmse=sqrt(ratio(candidate["quantization_square"], coordinates)),
        candidate_fp32_noise_rms=sqrt(ratio(candidate["fp_change_square"], coordinates)),
        candidate_noise_rms_in_q8_steps=sqrt(ratio(candidate["fp_noise_square_in_q8_units"], coordinates)),
        candidate_q8_noise_rms_in_fp32=sqrt(ratio(candidate["q8_change_square"], coordinates)),
        proposed_fp_changes=proposed["fp_changed"], proposed_q8_changes=proposed["q8_changed"],
        proposed_rounded_away=proposed["rounded_away"], proposed_clipped_away=proposed["clipped_away"],
        proposed_rounded_away_fraction=ratio(proposed["rounded_away"], proposed["fp_changed"]),
        proposed_clipped_away_fraction=ratio(proposed["clipped_away"], proposed["fp_changed"]),
        proposed_fp_delta_rms_l2=sqrt(ratio(proposed["fp_change_square"], len(steps))),
        installed_fp_changes=installed["fp_changed"], installed_q8_changes=installed["q8_changed"],
        installed_fp_delta_rms_l2=sqrt(ratio(installed["fp_change_square"], len(steps))),
        installed_q8_delta_rms_l2=sqrt(ratio(installed["q8_change_square"], len(steps))),
        installed_quantization_rmse=sqrt(ratio(installed["quantization_square"], installed["coordinates"])),
    )


def quant_summaries(cohorts):
    report, tensors = {}, []
    for (phase, stage, index, mode), runs in sorted(cohorts.items()):
        population, sigma, alpha = RECIPES[index]
        steps = [s for r in runs for s in r["steps"]]
        assert all(r["tensor_steps"] == runs[0]["tensor_steps"] for r in runs)
        aggregate = quantization(steps, population)
        for counter in ("unchanged_candidates", "repeated_in_population", "repeated_across_run"):
            aggregate[counter + "_fraction"] = ratio(sum(s[counter] for s in steps), aggregate["proposals"])
        aggregate.update(
            zero_spread_steps=sum(s["proposed_update"] is None for s in steps),
            q8_center_moves=sum(s["center_before_id"] != s["center_q8_id"] for s in steps),
            max_workspace_bytes=max(r["workspace_bytes"] for r in runs),
        )
        readouts = [r["curve"][-1]["validation"] for r in runs]
        for key in ("raw_exact", "combined"):
            gaps = [p["fp32"][key] - p["q8"][key] for p in readouts]
            aggregate[f"fp32_minus_q8_final_{key}_mean"] = mean(gaps)
            aggregate[f"fp32_minus_q8_final_{key}_max_abs"] = max(map(abs, gaps))
        report.setdefault(phase, {}).setdefault(stage, {}).setdefault(str(index), {})[mode] = aggregate
        for i, tensor in enumerate(runs[0]["tensor_steps"]):
            if tensor["editable_coordinates"]:
                tensors.append(dict(phase=phase, stage=stage, recipe_index=index, mode=mode,
                                    population=population, sigma_fp32=sigma, alpha=alpha,
                                    sigma_in_q8_steps=sigma / tensor["q8_step"], runs=len(runs), **tensor,
                                    **quantization(steps, population, i)))
    return report, tensors


def distributions(points):
    exact = [p["q8_raw_exact"] for p in points]
    return dict(evaluations=points[0]["evaluations"], n=len(exact), minimum=min(exact), median=median(exact),
                maximum=max(exact), mean=mean(exact), reached_95=sum(v >= 0.95 for v in exact),
                combined_mean=mean(p["q8_combined"] for p in points))


def describe(curves):
    groups = {}
    for row in curves:
        key = tuple(row[k] for k in ("stage", "group", "source", "method"))
        groups.setdefault(key, {}).setdefault(row["evaluations"], []).append(row)
    summary = {}
    for (stage, group, source, method), points in sorted(groups.items()):
        summary.setdefault(stage, {}).setdefault(group, {}).setdefault(source, {})[method] = [
            distributions(points[n]) for n in sorted(points)]
    return summary


def write_csv(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def trial_digest(path):
    return sha256(b"\n".join(sorted(path.read_bytes().splitlines())) + b"\n")


def verify_replay(work, replay):
    logs = {}
    for stage in STAGES:
        name = f"main-{stage}.jsonl"
        n = len(rows(work / name))
        assert trial_digest(work / name) == trial_digest(replay / name), stage
        logs[name] = dict(trials=n, sorted_lines_sha256=trial_digest(work / name))
    models = {}
    for path in sorted((replay / "models").iterdir()):
        local = work / "models" / path.name
        assert path.read_bytes() == local.read_bytes(), path.name
        models[path.name] = sha256(path.read_bytes())
    assert len(models) == 4 * sum(v["trials"] for v in logs.values())
    write_shared(work / "replay.json", json_bytes(dict(logs=logs, models=models)))


def audit_and_report(work, output, pack):
    parameters = [(name, tuple(param.shape)) for name, param in create_model(0).named_parameters()]
    scales = np.concatenate([np.full(int(np.prod(shape)), scale_for(name), dtype=np.float32)
                             for name, shape in parameters])
    roots, original = verify_inputs(work, parameters)
    files = ["sources.json", "starts.json", "t-matched.json", "matched-recovery.jsonl", "baselines-untrained.jsonl"]
    selections, cohorts, curves, search = {}, {}, [], []
    for stage in STAGES:
        paths = {phase: work / f"{phase}-{stage}.jsonl" for phase in ("pilot", "main")}
        selection = f"selected-{stage}.json"
        files.extend([selection, *(path.name for path in paths.values())])
        pilot = rows(paths["pilot"])
        selections[stage] = pilot_selection(paths["pilot"], stage, pilot)
        assert selections[stage] == load(work / selection)
        main = rows(paths["main"])
        expected = {(root, mode) for root in roots[stage] for mode in MODES}
        assert len(main) == len(expected) and {(r["root"], r["mode"]) for r in main} == expected
        for r in main:
            assert not r["pilot"] and r["stage"] == stage and r["recipe_index"] == selections[stage]["recipe_index"]
            audit_es(r)
            audit_endpoint(work, r, roots[stage][r["root"]], scales)
            curves.extend(curve_row(stage, r["group"], r["root"], r["mode"], "es", p) for p in r["curve"])
        for r in sorted(pilot + main, key=lambda v: (v["root"], v["mode"], v["recipe_index"])):
            cohorts.setdefault(("pilot" if r["pilot"] else "main", stage, r["recipe_index"], r["mode"]), []).append(r)
        if stage == "head":
            assert any(r["curve"][-1]["validation"]["fp32"]["raw_exact"] >= 0.95
                       for r in main if r["mode"] == "fp32")
        if stage == "untrained":
            search = main
    audit_baselines(work, curves, search)
    audit_t(work, curves, original)
    quant, tensors = quant_summaries(cohorts)
    curves.sort(key=lambda r: tuple(r[k] for k in ("stage", "group", "source", "method", "root", "evaluations")))
    if (work / "replay.json").exists():
        replay = load(work / "replay.json")
        for name, info in replay["logs"].items():
            assert info["sorted_lines_sha256"] == trial_digest(work / name)
        for name, digest in replay["models"].items():
            assert digest == sha256((work / "models" / name).read_bytes())
    report = dict(version=VERSION, selections=selections, readouts=describe(curves), quantization=quant)
    output.mkdir(parents=True, exist_ok=True)
    write_shared(output / "summary.json", json_bytes(report))
    write_csv(output / "curves.csv", curves)
    write_csv(output / "tensor-quantization.csv", tensors)
    if pack:
        files += ["replay.json", "provenance.json"]
        files += [str(p.relative_to(work)) for p in (work / "models").iterdir()]
        with ZipFile(output / "es-transformer-audit.zip", "w") as archive:
            for name in sorted(files):
                archive.writestr(ZipInfo(name), (work / name).read_bytes(), compress_type=ZIP_DEFLATED)
    print(f"Verified {sum(len(group) for group in cohorts.values())} ES runs and {len(curves)} public curve points.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    if args.replay is not None:
        verify_replay(args.work, args.replay)
    audit_and_report(args.work, args.output, args.pack)
