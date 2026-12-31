"""Preflight and train the paired supervised controls without opening the test banks."""

import argparse
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
import torch

from fitness_q import verified_archive
from generator import hash_weights
from model import create_model
from retrieval_references import ARMS, TRAIN_STEPS, command, load, rows
from train_frozen_core import (
    BATCH, LR, ROOT, SEEDS, STEPS, configure_torch, json_bytes, preflight, sha256,
    tensor_inputs, train_steps, write_shared,
)
from train_reference import save_fp32

BASE = "497e4991f4300650c659ed92827a89d6a3f84fd0"
PLAN = ROOT / "docs/phase-7.5-reference-plan.md"
RESULTS = ROOT / "docs/results/phase7-5/reference"
PREVIOUS = ROOT / "docs/results/phase7-4"
ENGINE_CRATE = ROOT / "crates/mind-engine"
BIN = ENGINE_CRATE / "target/release/examples"
ENGINE = BIN / "retrieval_references"
FRESH = {"character": 75201, "retrieval": 75202}
PREVIOUS_VALIDATION = (74201, 74626, 74810, 74820, 74830, 74840, 74850, 74940, 74941, 74950, 74970, 74971)
SLOTS = ("A-before", "A-final", "B-final")
PRECISIONS = ("fp32", "q8")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def save(path, data):
    write_shared(path, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode())


def score(split, predictions):
    return json.loads(subprocess.check_output([ENGINE, "score", split, "-"], input=predictions))


def validation_ids(seed):
    # Reproduce Bank::build's ID stream without generating test prompts or labels.
    prefix = b"order-balanced-byte-tasks-v1" + b"74v" + seed.to_bytes(8, "little")
    return ["74v" + sha256(prefix + i.to_bytes(4, "little"))[:24] for i in range(1024)]


def check_splits(training_ids, previous_ids):
    assert validation_ids(74201) == previous_ids
    seen = set(training_ids)
    for seed in PREVIOUS_VALIDATION:
        seen.update(validation_ids(seed))
    receipts = {}
    for task, seed in FRESH.items():
        ids = validation_ids(seed)
        assert len(set(ids)) == 1024 and seen.isdisjoint(ids), task
        seen.update(ids)
        receipts[task] = dict(seed=seed, tags=len(ids), tag_ids_sha256=sha256(json_bytes(ids)))
    return receipts


def historical_controls():
    raw = subprocess.check_output([BIN / "retrieval_preflight", "preflight"])
    assert raw == (PREVIOUS / "preflight.json").read_bytes()
    checks = {}
    for bank in json.loads(raw)["banks"]:
        if bank["benchmark"] == "retrieval":
            for entry in bank["controls"]:
                name = entry["control"]
                if name in ("oracle", "fixed_position"):
                    count = entry["observed"]["order_invariant_exact"]
                    assert count["correct"] == (count["total"] if name == "oracle" else 0)
                    checks[f"{bank['split']}/{name}"] = count
    assert len(checks) == 4

    directory = PREVIOUS / "references"
    archive = directory / "retrieval-references.zip"
    validation = []
    with verified_archive(archive, directory / "SHA256SUMS") as z:
        summary = load(directory / "summary.json")
        assert json.loads(z.read("summary.json")) == summary
        assert [(r["seed"], r["arm"]) for r in summary["trials"]] == [(s, a) for s in SEEDS for a in ARMS]
        old = {}
        for split in ("training", "discovery", "validation"):
            data = z.read(f"banks/{split}.json")
            assert sha256(data) == summary["plan"]["bank_sha256"][split]
            old[split] = json.loads(data)
            assert old[split] == command(ENGINE, "bank", split)
        for trial in summary["trials"]:
            name = f"{trial['seed']}/{trial['arm']}"
            counts = {}
            for precision in PRECISIONS:
                for split in ("discovery", "validation"):
                    predictions = z.read(f"{name}/{split}.{precision}.bin")
                    actual = score(split, predictions)["metrics"]
                    assert actual == trial["scores"][precision][split], (name, precision, split)
                rate = actual["order_invariant_exact"]
                assert rate["total"] == 12288 and 100 * rate["correct"] < 95 * rate["total"]
                counts[precision] = rate["correct"]
            if trial["arm"] != "untrained":
                validation.append(dict(seed=trial["seed"], arm=trial["arm"], **counts))
        prior = {s: json.loads(z.read(f"{s}/full/training.json")) for s in SEEDS}
    assert len(validation) == 18
    receipt = dict(public_preflight_sha256=sha256(raw), controls=checks,
                   reference_archive_sha256=sha256(archive.read_bytes()), rescored_arrays=96,
                   validation_groups=12288, trained_validation_hits=validation)
    return old, prior, receipt


def batches(seed, size, steps):
    return np.random.default_rng(seed + 9000).integers(size, size=(steps, BATCH), dtype=np.int64)


def batch_hash(indices):
    return sha256(indices.astype("<i8", copy=False).tobytes())


def prepare():
    assert git("rev-parse", "phase-7.4^{commit}").decode().strip() == BASE
    fixture = preflight()
    old, prior, receipt = historical_controls()
    directory = PREVIOUS / "fitness-q"
    with verified_archive(directory / "fitness-q-audit.zip", directory / "SHA256SUMS") as z:
        anchors = {s: json.loads(z.read(f"character_references/{s}/training.json")) for s in SEEDS[:3]}
    data, hashes, training_ids = {}, {}, set()
    for task, size in (("character", 1120), ("retrieval", 12384)):
        parts = [old[split] if task == "retrieval" else command(BIN / "fitness_q", "character-bank", split)
                 for split in ("training", "discovery")]
        ids = [tag["id"] for bank in parts for tag in bank["tags"]]
        assert len(ids) == len(set(ids)) and all(tag.startswith("74d") for tag in ids)
        training_ids.update(ids)
        pool = rows(parts[0]) + rows(parts[1])
        assert len(pool) == len({row["prompt"] for row in pool}) == size
        hashes[task] = sha256(json_bytes(pool))
        data[task] = tensor_inputs({"rows": pool}), torch.tensor([r["target"] for r in pool])
    previous_ids = [t["id"] for t in old["validation"]["tags"]]
    assert set(previous_ids).isdisjoint(training_ids)
    fresh = check_splits(training_ids, previous_ids)
    for task, records, steps in (("character", anchors, STEPS), ("retrieval", prior, TRAIN_STEPS)):
        for seed, record in records.items():
            assert record["initial_weight_hash"] == hash_weights(create_model(seed))
            assert record["task_dataset_sha256"] == hashes[task]
            assert record["minibatches_sha256"] == batch_hash(batches(seed, len(data[task][1]), steps))
    receipt.update(base_commit=BASE, protocol_sha256=sha256(PLAN.read_bytes()), fixture=fixture,
                   pool_sha256=hashes, prior_validation_seeds=PREVIOUS_VALIDATION, fresh=fresh)
    print("Public controls, 96 prediction arrays, training inputs and disjoint tag reservations verified.", flush=True)
    return receipt, data, anchors, prior


def train(output, receipt, data, anchors, prior):
    source = git("log", "-1", "--format=%H", "--", PLAN.relative_to(ROOT)).decode().strip()
    assert source and git("show", f"{source}:docs/results/phase7-5/reference/preflight.json") == receipt
    # Later analysis files may be added, but the committed training sources must stay intact.
    git("diff", "--exit-code", "--no-renames", "--diff-filter=MD", source, "--",
        "engine", ENGINE_CRATE.relative_to(ROOT), "tests/reference", PLAN.relative_to(ROOT))
    models = output / "checkpoints"
    models.mkdir()
    start = perf_counter()

    def fit(seed):
        character = batches(seed, len(data["character"][1]), STEPS)
        retrieval = batches(seed, len(data["retrieval"][1]), STEPS + TRAIN_STEPS)
        initial = prior[seed]["initial_weight_hash"]
        checkpoints = []

        def capture(label, model):
            stem = f"{seed}-{label}"
            fp32 = models / f"{stem}.safetensors"
            q8 = models / f"{stem}.babel"
            digest = save_fp32(fp32, model, "character" if label == "A-before" else "copy", "trained",
                               experiment="phase-7.5-paired-reference-v1", slot=label,
                               initialization_seed=str(seed), git_commit=source)
            export = command(ENGINE, "quantize", fp32, q8)
            assert export["provenance"]["fp32_weight_hash"] == digest
            assert export["format"] == "babel-q8-v1"
            checkpoints.append(dict(slot=label, fp32_weight_hash=digest, model_id=export["model_id"],
                                    selection_steps=STEPS if label != "B-final" else 0,
                                    retrieval_steps={"A-before": 0, "A-final": TRAIN_STEPS,
                                                     "B-final": STEPS + TRAIN_STEPS}[label],
                                    fp32_sha256=sha256(fp32.read_bytes()), q8_sha256=sha256(q8.read_bytes()),
                                    saturated=export["saturated"]))

        def initialize():
            model = create_model(seed).train()
            assert hash_weights(model) == initial and sum(p.numel() for p in model.parameters()) == 108288
            return model, torch.optim.AdamW(model.parameters(), lr=LR)

        model, optimizer = initialize()
        before = train_steps(model, optimizer, *data["character"], character)
        if seed in anchors:
            assert hash_weights(model) == anchors[seed]["fp32_weight_hash"]
        capture("A-before", model)
        after = train_steps(model, optimizer, *data["retrieval"], retrieval[STEPS:])
        capture("A-final", model)
        model, optimizer = initialize()
        direct = train_steps(model, optimizer, *data["retrieval"], retrieval[:TRAIN_STEPS])
        historical = hash_weights(model)
        assert historical == prior[seed]["fp32_weight_hash"]
        tail = train_steps(model, optimizer, *data["retrieval"], retrieval[TRAIN_STEPS:])
        capture("B-final", model)
        print(f"Seed {seed}: both paths complete, historical weights verified.", flush=True)
        return dict(seed=seed, initial_weight_hash=initial, direct_step_1000_hash=historical,
                    minibatch_seed=seed + 9000, character_batches=batch_hash(character),
                    retrieval_batches=batch_hash(retrieval), common_tail=batch_hash(retrieval[STEPS:]),
                    losses=dict(A_selection=before, A_retrieval=after, B_first_1000=direct, B_last_600=tail),
                    checkpoints=checkpoints)

    pairs = [fit(seed) for seed in SEEDS]
    save(output / "frozen-cohort.json", dict(training_commit=source, preflight_sha256=sha256(receipt),
         seeds=SEEDS, steps_per_path=STEPS + TRAIN_STEPS, batch_size=BATCH, learning_rate=LR,
         q8_codec="babel-q8-v1", pairs=pairs))
    save(output / "training-run.json", dict(seconds=perf_counter() - start, workers=1,
         torch_threads=torch.get_num_threads(), torch=torch.__version__, numpy=np.__version__,
         python=platform.python_version(), machine=platform.machine(), engine_sha256=sha256(ENGINE.read_bytes())))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Python assertions must be enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "train"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    configure_torch()
    result, pools, previous_char, previous_retrieval = prepare()
    args.output.mkdir(parents=True, exist_ok=True)
    proof = args.output / "preflight.json"
    save(proof, result)
    if args.phase == "train":
        train(args.output, proof.read_bytes(), pools, previous_char, previous_retrieval)
