"""Prepare, freeze and audit the paired U/V transformer ES experiment."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from fitness_q import verified_archive
from recovery_t import q8, audit_recovery
from generate_babel_reference import MAGIC
from train_frozen_core import ROOT, json_bytes, sha256, write_shared

VERSION = "phase-7.4-es-transformer-v1"
PLAN = ROOT / "docs/phase-7.4-es-transformer-plan.md"
STAGES = ("head", "recovery", "untrained")
MODES = ("fp32", "latent_q8", "projected_q8")
RECIPES = (
    (16, 0.015625, 0.0625), (32, 0.015625, 0.0625), (64, 0.015625, 0.0625),
    (128, 0.015625, 0.0625), (32, 0.00390625, 0.0625), (32, 0.046875, 0.0625),
    (32, 0.015625, 0.015625), (32, 0.015625, 0.25), (32, 0.0009765625, 0.0009765625),
)


def load(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def prepare(work):
    evidence = ROOT / "docs/results/phase7-4"
    q = evidence / "fitness-q"
    heads = {}
    with verified_archive(q / "fitness-q-audit.zip", q / "SHA256SUMS") as archive:
        named = {v["name"]: v["model_id"] for v in json.loads(archive.read("cohort.json"))["models"]}
        for seed in (226, 7, 73):
            name = f"reference-character-full-{seed}"
            data = archive.read(f"models/{name}.babel")
            q8(data, named[name])
            write_shared(work / f"head-{seed}.babel", data)
            heads[str(seed)] = named[name]
    recovery = evidence / "recovery"
    unpacked = work / "experiment-t"
    unpacked.mkdir()
    with verified_archive(recovery / "recovery-audit.zip", recovery / "SHA256SUMS") as archive:
        starts = json.loads(archive.read("starts.json"))
        assert starts == load(recovery / "starts.json")
        for start in starts["starts"]:
            file = start["address_file"]
            assert file == f"starts/{start['name']}.babel"
            data = archive.read(file)
            q8(data, start["model_id"])
            assert sha256(data) == start["address_sha256"]
        archive.extractall(unpacked)
    (work / "starts").mkdir()
    for start in starts["starts"]:
        file = start["address_file"]
        write_shared(work / file, (unpacked / file).read_bytes())
    write_shared(work / "starts.json", (unpacked / "starts.json").read_bytes())
    write_shared(work / "sources.json", json_bytes(dict(
        plan_sha256=sha256(PLAN.read_bytes()), trained_reference_ids=heads,
        recovery_manifest_sha256=sha256((work / "starts.json").read_bytes()),
    )))


def audit_es(run):
    assert run["type"] == "es" and run["version"] == VERSION
    stage, mode, pilot = (run[k] for k in ("stage", "mode", "pilot"))
    assert stage in STAGES and mode in MODES
    recipe = run["recipe"]
    population, sigma, alpha = RECIPES[run["recipe_index"]]
    assert (recipe["population"], recipe["sigma"], recipe["alpha"]) == (population, sigma, alpha)
    assert run["config"]["workers"] == 1 and run["workspace_bytes"] <= run["config"]["memory_budget_bytes"]
    cap = 136 if pilot else (1041 if stage == "head" else 250)
    assert run["evaluation_cap"] == cap
    assert run["evaluations"] == 1 + (cap-1)//(population+1)*(population+1)
    assert run["optimization_logits"] == run["evaluations"] * 96
    assert sum(t["editable_coordinates"] for t in run["tensor_steps"]) == dict(head=16640,recovery=260,untrained=108288)[stage]
    assert run["validation_logits"] == (128 if pilot else 512)*2*(len(run["curve"])+1)
    assert run["curve"][-1]["evaluations"] == run["evaluations"]
    assert run["curve"][-1]["q8_id"] == run["incumbent_q8_id"]
    seen = set()
    before = run["root_id"]
    for i, step in enumerate(run["steps"], 1):
        assert step["iteration"] == i and step["evaluations"] == 1+i*(population+1)
        assert step["center_before_id"] == before
        ids = step["candidate_ids"]
        assert len(ids) == population
        assert step["unchanged_candidates"] == ids.count(before)
        assert step["repeated_in_population"] == population-len(set(ids))
        assert step["repeated_across_run"] == population-len(set(ids)-seen)
        assert sum(t["coordinates"] for t in step["candidate_tensors"]) == population*sum(
            t["editable_coordinates"] for t in run["tensor_steps"])
        if mode == "projected_q8":
            assert all(t["quantization_square"] == 0.0 for t in step["installed_update"])
        if step["report"]["update"] == "skipped_zero_spread":
            assert step["proposed_update"] is None and step["center_q8_id"] == before
        seen.update(ids)
        before = step["center_q8_id"]
    assert before == run["final_center_q8_id"]


def pilot_selection(audit, stage, runs):
    total_roots = 2 if stage == "recovery" else 1
    assert len(runs) == total_roots * len(MODES) * len(RECIPES)
    groups = []
    for index in range(len(RECIPES)):
        subset = sorted((r for r in runs if r["recipe_index"] == index), key=lambda r: (r["root"],r["mode"]))
        assert len(subset) == total_roots*len(MODES)
        assert all(r["pilot"] and r["stage"] == stage for r in subset)
        assert set(Counter(r["mode"] for r in subset).values()) == {total_roots}
        assert {r["mode"] for r in subset} == set(MODES)
        for r in subset:
            audit_es(r)
        q8_dev = [r["curve"][-1]["validation"]["q8"] for r in subset]
        groups.append(dict(recipe_index=index, population=RECIPES[index][0],
                           raw_exact=mean(v["raw_exact"] for v in q8_dev), combined=mean(v["combined"] for v in q8_dev)))
    winner = min(groups,key=lambda g:(-g["raw_exact"], -g["combined"],g["population"],g["recipe_index"]))
    return dict(
        stage=stage,recipe_index=winner["recipe_index"],pilot_sha256=sha256(audit.read_bytes()),
        development=groups)


def select(work, stage):
    source = load(work / "sources.json")
    assert source["plan_sha256"] == sha256(PLAN.read_bytes())
    audit = work / f"pilot-{stage}.jsonl"
    selection = pilot_selection(audit, stage, rows(audit))
    write_shared(work / f"selected-{stage}.json", json_bytes(selection))
    print(stage, selection["development"][selection["recipe_index"]], flush=True)


def match_t(work):
    recovery = rows(work / "main-recovery.jsonl")
    costs = {tuple(p["evaluations"] for p in r["curve"]) for r in recovery}
    assert len(costs) == 1 and len(recovery) == 24
    requested = set(costs.pop())
    directory = work / "t-checkpoints"
    directory.mkdir(exist_ok=True)
    archived = work / "experiment-t"
    starts = load(archived / "starts.json")
    matched = []

    def retain(run, ordinal, identity, raw):
        if ordinal in requested:
            data = MAGIC + raw + bytes.fromhex(identity)
            q8(data, identity)
            write_shared(directory / f"{identity}.babel", data)
            matched.append(dict(
                start=run["start"], group=run["severity"], method=run["method"],
                evaluations=ordinal, model_id=identity,
            ))

    _, original = audit_recovery(archived, starts, visit_incumbent=retain)
    assert len(matched) == len(original) * len(requested)
    write_shared(work / "t-matched.json", json_bytes(matched))
    print(f"Replayed 32 Experiment T runs at costs {sorted(requested)}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "select", "match-t"):
        command = sub.add_parser(name)
        command.add_argument("work", type=Path)
        if name == "select":
            command.add_argument("stage", choices=STAGES)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.work)
    elif args.command == "select":
        select(args.work,args.stage)
    else:
        match_t(args.work)


if __name__ == "__main__":
    main()
