"""Verify Phase 7.2 evidence and write per-seed result tables without running inference."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


EXPOSURES = ("base", "delimiters", "position", "input_symbols", "target_coding", "both_symbols")
MAGIC = b"LOM-BABEL-Q8-V1\0"
SCOPES = {"full_model": 108288, "frozen_core": 41216, "output_only": 16640}
INTERFACE = {"token_embedding.weight", "position_embedding.weight", "byte_head.weight", "byte_head.bias"}
HEAD = {"byte_head.weight", "byte_head.bias"}


def load(path):
    return json.loads(path.read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def close(actual, expected):
    assert math.isclose(actual, expected, rel_tol=0, abs_tol=1e-10), (actual, expected)


def slices():
    layers = (
        ("self_attn.in_proj_weight", 12288), ("self_attn.in_proj_bias", 192),
        ("self_attn.out_proj.weight", 4096), ("self_attn.out_proj.bias", 64),
        ("linear1.weight", 8192), ("linear1.bias", 128),
        ("linear2.weight", 8192), ("linear2.bias", 64),
        ("norm1.weight", 64), ("norm1.bias", 64), ("norm2.weight", 64), ("norm2.bias", 64),
    )
    layout = [("token_embedding.weight", 16384), ("position_embedding.weight", 8192)]
    for layer in (0, 1):
        layout.extend((f"blocks.layers.{layer}.{name}", length) for name, length in layers)
    layout.extend((("blocks.norm.weight", 64), ("blocks.norm.bias", 64),
                   ("byte_head.weight", 16384), ("byte_head.bias", 256)))
    offset = 0
    result = {}
    for name, length in layout:
        result[name] = slice(offset, offset + length)
        offset += length
    assert offset == 108288
    return result


def check_mask(archive, root, winner, scope):
    layout = slices()
    mutable = {"full_model": layout.keys(), "frozen_core": INTERFACE, "output_only": HEAD}[scope]
    frozen = [name for name in layout if name not in mutable]
    evidence = archive["frozen_core"]
    assert evidence["mask"]["scope"] == scope
    assert evidence["mask"]["version"] == "frozen-core-parameter-mask-v1"
    assert evidence["mask"]["mutable_parameters"] == SCOPES[scope]
    assert evidence["mask"]["frozen_parameters"] == 108288 - SCOPES[scope]
    assert evidence["mask"]["mutable_tensors"] == [name for name in layout if name in mutable]
    before = [{"tensor": name, "sha256": digest(root[layout[name]])} for name in frozen]
    assert before == evidence["frozen_before"] == evidence["frozen_after"]
    assert all(root[layout[name]] == winner[layout[name]] for name in frozen)
    allow = bytearray(108288)
    for name in mutable:
        span = layout[name]
        allow[span] = b"\x01" * (span.stop - span.start)
    return allow


def trial_metrics(spec, directory, source_revision):
    archive = load(directory / "archive.json")
    result = load(directory / "metrics.json")
    config = spec["config"]
    frozen = config["frozen_core"]
    scope = frozen["scope"]
    work = archive["work"]
    records = archive["records"]
    assert config == archive["config"] and spec == result["trial"]
    assert source_revision in archive["runtime"]
    assert archive["address_version"] == "babel-q8-v1"
    assert archive["architecture"] == [108288, 128, 256, 2, 4, 64, 128]
    assert archive["generator_version"] == "frozen-core-byte-tasks-v1"
    assert archive["selection"] == "frozen-core-fitness-v1"
    assert not archive["supplied_hex"] and records[0]["origin"]["kind"] == "seeded"
    root = bytes.fromhex(archive["frozen_core"]["root_hex"])
    winner = bytes.fromhex(archive["winner_hex"])
    assert len(root) == len(winner) == 108288
    assert digest(MAGIC + root) == records[0]["id"] == archive["frozen_core"]["root_id"]
    assert digest(MAGIC + winner) == records[archive["winner"]]["id"]
    allow = check_mask(archive, root, winner, scope)
    assert result["stop"] == archive["stop_reason"] == "inference_budget"
    assert [m["calls"] for m in result["milestones"]] == spec["budgets"]
    assert work["inference_calls"] == work["target_bytes"] == work["tasks"] == config["max_calls"]
    assert len(records) * 48 == work["inference_calls"] and len(records) == work["models"]
    assert len({r["id"] for r in records}) == len(records)
    assert work["peak_accounted_bytes"] <= config["memory_mib"] * 1048576
    s = frozen["mutation_size"]
    size = s["count"] if s["mode"] == "absolute" else round(SCOPES[scope] * config["mutation"]["rate"])
    counts = Counter()
    for i, record in enumerate(records):
        origin = record["origin"]
        kind = origin["kind"]
        counts[kind] += 1
        if kind == "sample":
            assert record["root"] == i and origin["distribution"] == "uniform"
        if kind == "mutation":
            changes = origin["changes"]
            assert len(changes) == len({c["index"] for c in changes}) == size
            assert origin["parent"] < i and record["root"] == records[origin["parent"]]["root"]
            for c in changes:
                assert allow[c["index"]]
                delta = abs(c["after"] - c["before"])
                assert 1 <= delta <= config["mutation"]["strength"]
                counts["edits"] += 1
                counts["delta"] += delta
    physical = work["frozen_core"]
    assert counts["seeded"] == 1 and counts["supplied"] == 0
    assert counts["mutation"] == physical["mutations"]
    assert counts["sample"] == physical["independent_samples"]
    assert counts["edits"] == physical["mutated_codes"] and counts["delta"] == physical["mutation_delta_q8"]
    cached = scope == "output_only" and frozen["cache_readout"]
    assert physical["transformer_calls"] == (48 if cached else config["max_calls"])
    assert physical["readouts"] == config["max_calls"]
    assert physical["cached_readouts"] == (config["max_calls"] if cached else 0)
    for m in result["milestones"]:
        best = min(records[:m["calls"] // 48], key=lambda r: (-r["score"]["fitness"], r["id"]))
        assert (m["model_id"], m["score"]) == (best["id"], best["score"])
    check_thresholds(result["thresholds"], records, frozen["benchmark"])
    return result


def check_thresholds(stages, records, task):
    primary = "pair_exact" if task == "retrieval" else "exact"
    limits = (0.25, 0.50) if task == "retrieval" else (0.50, 0.75)
    parameters = [("answer_mass", 0.50), ("conditional_accuracy", 0.50), ("correct_sensitivity", 0.25)]
    parameters.extend((primary, n) for n in limits)
    assert [(s["metric"], s["value"]) for s in stages] == parameters
    found = {}
    incumbent = None
    for i, record in enumerate(records):
        ranking = (-record["score"]["fitness"], record["id"])
        if incumbent is None or ranking < incumbent:
            incumbent = ranking
            rates = dict(record["score"]["frozen_core"], exact=record["score"]["exact_rate"])
            for metric, threshold in parameters:
                if rates[metric] >= threshold:
                    found.setdefault((metric, threshold), ((i + 1) * 48, record["id"]))
    for stage, key in zip(stages, parameters, strict=True):
        assert (stage["first_calls"], stage["first_model"]) == found.get(key, (None, None))


def check_bank(bank, comparisons, id):
    suite = bank["suite"]
    profile = bank["profile"]
    metrics = bank["metrics"]
    answers = bank["answers"]
    retrieval = suite["benchmark"] == "retrieval"
    assert profile["model_id"] == id
    assert len(answers) == profile["inference_calls"] == suite["rounds"] * (24 if retrieval else 4)
    outputs = Counter(a["raw"] for a in answers)
    exact = []
    for answer, row in zip(answers, profile["examples"], strict=True):
        assert row["prompt"][1] in ("6", "7", "A", "B", "C", "D")
        assert row["generated"] == [answer["raw"]] and ord(row["target"]) == answer["target"]
        exact.append(answer["raw"] == answer["target"])
        close(answer["target_log_probability"], answer["log_answer_mass"] + answer["log_conditional_target"])
    close(profile["exact_rate"], statistics.mean(exact))
    close(metrics["answer_mass"], statistics.mean(math.exp(a["log_answer_mass"]) for a in answers))
    close(metrics["conditional_target_probability"], statistics.mean(math.exp(a["log_conditional_target"]) for a in answers))
    close(metrics["conditional_accuracy"], statistics.mean(a["restricted"] == a["target"] for a in answers))
    close(metrics["output_entropy"], -sum((n / len(answers)) * math.log(n / len(answers)) for n in outputs.values()))
    close(metrics["dominant_output_rate"], max(outputs.values()) / len(answers))
    primary = profile["exact_rate"]
    if retrieval:
        pair_score = statistics.mean(a and b for a, b in zip(exact[::2], exact[1::2], strict=True))
        close(metrics["pair_exact"], pair_score)
        primary = pair_score
        for a, b in zip(profile["examples"][::2], profile["examples"][1::2], strict=True):
            assert a["prompt"][:-2] == b["prompt"][:-2] and a["target"] != b["target"]
            assert a["prompt"][-2] == "a" and b["prompt"][-2] == "b"
    start = math.sqrt(math.log(2 * comparisons / 0.05) / (2 * suite["rounds"]))
    close(bank["primary_interval"][0], max(0, primary - start))
    close(bank["primary_interval"][1], min(1, primary + start))
    for reaction in bank["sensitivity"]:
        assert 0 <= reaction["changed_output"] <= reaction["pairs"]
        assert 0 <= reaction["correct"] <= reaction["pairs"]
        assert 0 <= reaction["mean_total_variation"] <= 1 + 1e-12
    close(metrics["correct_sensitivity"], statistics.mean(p["correct"] / p["pairs"] for p in bank["sensitivity"]))
    return dict(condition=suite["condition"], split=suite["split"], exact=profile["exact_rate"],
                logp=profile["mean_log_probability"], **metrics, interval=bank["primary_interval"],
                paired=bank["matched_base"], sensitivity=bank["sensitivity"], controls=bank["controls"])


def check_finalists(entrants, results):
    groups = {}
    for result in results:
        trial = result["trial"]
        settings = trial["config"]["frozen_core"]
        if trial["group"] == "repeat":
            continue
        key = (settings["benchmark"], settings["scope"], trial["group"])
        m = result["milestones"][2]
        score = m["score"]
        primary = score["frozen_core"]["pair_exact"]
        primary = score["exact_rate"] if primary is None else primary
        ranking = (-primary, -score["fitness"], m["model_id"])
        if key not in groups or ranking < groups[key][0]:
            groups[key] = (ranking, trial["id"], m)
    selected = {entry["origin"]["trial"]: entry for entry in entrants if entry["origin"]["source"] == "search"}
    assert len(selected) == len(groups)
    for _, trial, milestone in groups.values():
        entry = selected[trial]
        assert (entry["model_id"], entry["origin"]["calls"]) == (milestone["model_id"], milestone["calls"])
        check_reserialized_score(entry["origin"]["score"], milestone["score"])


def check_reserialized_score(archived, original):
    assert archived.keys() == original.keys()
    for key, value in original.items():
        if isinstance(value, dict):
            check_reserialized_score(archived[key], value)
        elif isinstance(value, float):
            assert abs(archived[key] - value) <= math.ulp(value), (key, archived[key], value)
        else:
            assert archived[key] == value


def assessment_rows(root, plan, results):
    selection = load(root / "finalists/selection.json")
    assert selection["search_git_commit"] == plan["git_commit"]
    entrants = selection["entrants"]
    assert len(entrants) == 56 and selection["comparisons"] == len(entrants) * 7
    assert Counter(entry["origin"]["source"] for entry in entrants) == {"search": 20, "trained": 36}
    check_finalists(entrants, results)
    outputs = []
    for entry in entrants:
        name = entry["name"]
        file = (root / "finalists" / f"{name}.babel").read_bytes()
        assert len(file) == 108336 and file[:16] == MAGIC
        assert digest(file[:-32]) == file[-32:].hex() == entry["model_id"]
        bundle = load(root / "assessments" / f"{name}.json")
        report = bundle["report"]
        assert entry == bundle["entrant"]
        assert report["seed"] == plan["test_seed"] and report["rounds"] == 64
        assert report["comparisons"] == selection["comparisons"] and not report["exploratory"]
        assert report["validation"]["suite"]["split"] == "validation"
        assert [x["suite"]["condition"] for x in report["held_out"]] == list(EXPOSURES)
        original, coding = (report["held_out"][i]["profile"]["examples"] for i in (0, 4))
        assert all(a["prompt"] == b["prompt"] and a["target"] != b["target"]
                   for a, b in zip(original, coding, strict=True))
        assert report["held_out"][4]["matched_base"]["mean_total_variation"] == 0
        outputs.append(dict(entrant=entry, banks=[check_bank(bank, selection["comparisons"], entry["model_id"])
                                                   for bank in [report["validation"], *report["held_out"]]]))
    return outputs


def export_tables(out, results, assessments):
    out.mkdir(parents=True, exist_ok=True)
    searches = []
    for result in results:
        trial = result["trial"]
        config = trial["config"]
        f = config["frozen_core"]
        for m in result["milestones"]:
            w, score = m["work"], m["score"]
            searches.append(dict(task=f["benchmark"], scope=f["scope"], initial_seed=f["initialization_seed"],
                                 group=trial["group"], search_seed=config["seed"], budget=m["calls"],
                                 model=m["model_id"], logp=score["mean_log_probability"], raw_exact=score["exact_rate"],
                                 fitness=score["fitness"], **score["frozen_core"], seconds=m["elapsed_seconds"],
                                 models=w["models"], prompt_bytes=w["guided"]["prompt_bytes"], target_bytes=w["target_bytes"],
                                 processed_tokens=w["guided"]["processed_tokens"], accounted_bytes=w["peak_accounted_bytes"],
                                 **w["frozen_core"]))
    held = [dict(model=e["entrant"]["name"], task=e["entrant"]["task"], source=e["entrant"]["origin"]["source"],
                 **{k: v for k, v in bank.items() if isinstance(v, (str, float, int)) or v is None},
                 interval_low=bank["interval"][0], interval_high=bank["interval"][1])
            for e in assessments for bank in e["banks"]]
    for name, rows in [("discovery-by-seed.csv", searches), ("independent-assessment.csv", held)]:
        with (out / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--tables", type=Path)
    args = parser.parse_args()
    plan = load(args.root / "plan.json")
    assert plan["version"] == "frozen-core-search-study-v1" and len(plan["trials"]) == 132
    results = [trial_metrics(t, args.root / "trials" / t["id"], plan["git_commit"]) for t in plan["trials"]]
    held = assessment_rows(args.root, plan, results)
    if args.tables:
        export_tables(args.tables, results, held)
    print(f"Verified {len(results)} search archives, {sum(len(r['milestones']) for r in results)} milestones, "
          f"and {sum(len(x['banks']) for x in held)} assessment banks.")


if __name__ == "__main__":
    main()
