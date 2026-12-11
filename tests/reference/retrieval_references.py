"""Fit and audit Phase 7.4 order-balanced retrieval controls on public development banks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import torch

from evaluate_reference import import_model
from generator import hash_weights
from generate_babel_reference import MAGIC
from train_frozen_core import (
    BATCH, LR, ROOT, SEEDS, TORCH_SEED, configure_torch, frozen_checksums, json_bytes,
    preflight, sha256, tensor_inputs, train_arm, write_shared,
)

EXPERIMENT = "phase-7.4-order-balanced-retrieval-references-v1"
ARMS = ("untrained", "output_only", "frozen_core", "full")
TRAIN_STEPS = 1_000
SPLITS = ("training", "discovery", "validation")
DATASET_SEEDS = {"training": 74001, "discovery": 74101, "validation": 74201}
RELIABLE_RATE = 0.95
FP32_ATOL = 0.0002


def command(binary, *args):
    return json.loads(subprocess.check_output([binary, *args]))


def load(path):
    return json.loads(path.read_bytes())


def rows(bank):
    return [row for tag in bank["tags"] for row in tag["rows"]]


def write(path, value):
    write_shared(path, json_bytes(value))


def path_for(root, seed, arm):
    return root / str(seed) / arm


def train(args):
    attestation = preflight()
    root = args.output
    (root / "banks").mkdir(parents=True, exist_ok=True)
    banks = {split: command(args.engine, "bank", split) for split in SPLITS}
    seen = set()
    for split, bank in banks.items():
        prompts = {row["prompt"] for row in rows(bank)}
        assert len(prompts) == len(rows(bank)) and seen.isdisjoint(prompts), split
        seen.update(prompts)
        write(root / "banks" / f"{split}.json", bank)

    training = rows(banks["training"]) + rows(banks["discovery"])
    inputs = tensor_inputs({"rows": training})
    labels = torch.tensor([row["target"] for row in training])
    plan = dict(
        experiment=EXPERIMENT, dataset_version=banks["training"]["version"],
        initialized_from="untrained Seed Library FP32", seeds=SEEDS, arms=ARMS,
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        source_hashes=attestation, dataset_seeds=DATASET_SEEDS,
        bank_rows={split: len(rows(bank)) for split, bank in banks.items()},
        bank_sha256={split: sha256((root / "banks" / f"{split}.json").read_bytes()) for split in SPLITS},
        optimizer="AdamW", updates=TRAIN_STEPS, batch_size=BATCH, learning_rate=LR,
        pytorch_seed=TORCH_SEED, python=platform.python_version(), torch=torch.__version__,
        numpy=np.__version__, host=platform.platform(), device="CPU", threads=torch.get_num_threads(),
        validation_reliable_min=RELIABLE_RATE, training_includes_discovery=True,
        training_pool_sha256=sha256(json_bytes(training)),
        engine_binary_sha256=sha256(args.engine.read_bytes()),
        parity_binary_sha256=sha256(args.parity_engine.read_bytes()), fp32_dtype="float32",
    )
    write(root / "plan.json", plan)
    plan_hash = sha256((root / "plan.json").read_bytes())

    def run_seed(seed):
        indices = np.random.default_rng(seed + 9000).integers(
            len(labels), size=(TRAIN_STEPS, BATCH), dtype=np.int64,
        )
        for arm in ARMS:
            path = path_for(root, seed, arm)
            provenance = dict(
                plan_sha256=plan_hash, git_commit=plan["git_commit"],
                task_dataset_sha256=plan["training_pool_sha256"],
                minibatches_sha256=sha256(indices.astype("<i8", copy=False).tobytes()),
            )
            if not path.exists():
                train_arm(path, "retrieve", seed, arm, inputs, labels, indices, provenance,
                          experiment=EXPERIMENT)
            record = load(path / "training.json")
            assert all(record[key] == value for key, value in provenance.items())
            assert (record["initialization_seed"], record["variant"]) == (seed, arm)
            assert record["steps"] == (0 if arm == "untrained" else TRAIN_STEPS)
            assert record["frozen_before"] == record["frozen_after"]
            yield dict(seed=seed, arm=arm, fp32_weight_hash=record["fp32_weight_hash"],
                       checkpoint_sha256=sha256((path / "model.safetensors").read_bytes()))

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        cohort = [entry for group in pool.map(lambda seed: list(run_seed(seed)), SEEDS) for entry in group]
    write(root / "frozen-cohort.json", dict(plan_sha256=plan_hash, models=cohort))


@torch.inference_mode()
def predict(model, inputs):
    return np.concatenate([
        model(batch)[:, -1].argmax(dim=-1).numpy().astype(np.uint8)
        for batch in inputs.split(256)
    ])


@torch.inference_mode()
def parity(binary, model, path, bank_rows, inputs, expected, model_id):
    end = len(bank_rows) - 48
    indices = [*range(4), *range(end, end + 4)]
    logits = model(inputs[indices])[:, -1].numpy()
    max_error = 0.0
    greedy_differences = 0
    for i, index in enumerate(indices):
        result = command(binary, "reference-parity", path, bank_rows[index]["prompt"], "1")
        restored_id = result.get("model_id") or "fp32:" + result["fp32_weight_hash"]
        assert restored_id == model_id
        native = np.array(result["logits"], dtype=np.float32)
        error = float(np.abs(native - logits[i]).max())
        assert error <= FP32_ATOL, (path, error)
        greedy = result["greedy"][0]
        if greedy != expected[index]:
            assert float(native[greedy] - native[expected[index]]) <= 2 * FP32_ATOL
            greedy_differences += 1
        max_error = max(max_error, error)
    return dict(rows=len(indices), max_abs_logit_error=max_error, greedy_differences=greedy_differences)


def assess(args):
    root = args.output
    plan = load(root / "plan.json")
    freeze = load(root / "frozen-cohort.json")
    assert freeze["plan_sha256"] == sha256((root / "plan.json").read_bytes())
    assert plan["experiment"] == EXPERIMENT and plan["seeds"] == list(SEEDS) and plan["arms"] == list(ARMS)
    assert plan["engine_binary_sha256"] == sha256(args.engine.read_bytes())
    assert plan["parity_binary_sha256"] == sha256(args.parity_engine.read_bytes())
    assert [(trial["seed"], trial["arm"]) for trial in freeze["models"]] == [
        (seed, arm) for seed in SEEDS for arm in ARMS
    ]
    for trial in freeze["models"]:
        checkpoint = path_for(root, trial["seed"], trial["arm"]) / "model.safetensors"
        assert sha256(checkpoint.read_bytes()) == trial["checkpoint_sha256"], checkpoint
    bank_rows = {}
    for split in ("discovery", "validation"):
        bank = root / "banks" / f"{split}.json"
        assert sha256(bank.read_bytes()) == plan["bank_sha256"][split]
        assert command(args.engine, "bank", split) == load(bank)
        bank_rows[split] = rows(load(bank))
    inputs = {split: tensor_inputs({"rows": bank}) for split, bank in bank_rows.items()}
    oracle = {split: command(args.engine, "score", split, "oracle")["metrics"] for split in inputs}
    assert all(m["order_invariant_exact"]["correct"] == m["order_invariant_exact"]["total"]
               for m in oracle.values())

    def run_trial(trial):
        seed, arm = trial["seed"], trial["arm"]
        path = path_for(root, seed, arm)
        training = load(path / "training.json")
        untrained = path_for(root, seed, "untrained")
        root_training = load(untrained / "training.json")
        assert training["initial_weight_hash"] == root_training["fp32_weight_hash"]
        assert training["minibatches_sha256"] == root_training["minibatches_sha256"]
        fp32_path, q8_path = path / "model.safetensors", path / "model.babel"
        audit = command(args.engine, "quantize", fp32_path, q8_path)
        fp32, fp32_id = import_model(fp32_path)
        assert fp32_id == "fp32:" + trial["fp32_weight_hash"]
        assert audit["provenance"]["fp32_weight_hash"] == trial["fp32_weight_hash"]
        frozen = training["frozen_before"]
        for name, parameter in fp32.named_parameters():
            parameter.requires_grad_(name not in frozen)
        assert frozen_checksums(fp32) == frozen == training["frozen_after"]
        assert all(frozen[name] == root_training["frozen_before"][name] for name in frozen)
        assert sum(p.numel() for p in fp32.parameters() if p.requires_grad) == training["trainable_count"]

        q8, q8_id = import_model(q8_path)
        assert q8_id == audit["model_id"] and hash_weights(q8) == audit["decoded_weight_hash"]
        if frozen and arm != "untrained":
            codes = q8_path.read_bytes()
            root_codes = (untrained / "model.babel").read_bytes()
            for tensor in audit["tensors"]:
                if tensor["name"] in frozen:
                    start = len(MAGIC) + tensor["offset"]
                    end = start + tensor["elements"]
                    assert codes[start:end] == root_codes[start:end], (seed, arm, tensor["name"])
        scores = {}
        predictions = {}
        for precision, model, checkpoint, identity in (
            ("fp32", fp32, fp32_path, fp32_id), ("q8", q8, q8_path, q8_id),
        ):
            scores[precision] = {}
            for split, tokens in inputs.items():
                predicted = predict(model, tokens)
                prediction_path = path / f"{split}.{precision}.bin"
                write_shared(prediction_path, predicted.tobytes())
                evidence = command(args.engine, "score", split, prediction_path)
                scores[precision][split] = evidence["metrics"]
                if split == "validation":
                    predictions[precision] = predicted
                    scores[precision]["native_parity"] = parity(
                        args.parity_engine, model, checkpoint, bank_rows[split], tokens, predicted, identity,
                    )
        result = dict(trial, model_id=q8_id, address_sha256=sha256(q8_path.read_bytes()),
                      trainable_count=training["trainable_count"], training_seconds=training["seconds"],
                      validation_formats_agree=int(np.count_nonzero(predictions["fp32"] == predictions["q8"])),
                      saturated=audit["saturated"], scores=scores)
        write(path / "quantization.json", audit)
        write(path / "assessment.json", result)
        invariant = [v["validation"]["order_invariant_exact"] for v in scores.values()]
        print(f"{seed:5} {arm:12} order-invariant FP32/Q8 " + " / ".join(
            f"{count['correct']}/{count['total']}" for count in invariant
        ), flush=True)
        return result

    # Export all untrained Q8 roots before the frozen byte checks on trained arms.
    for seed in SEEDS:
        path = path_for(root, seed, "untrained")
        command(args.engine, "quantize", path / "model.safetensors", path / "model.babel")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        trials = list(pool.map(run_trial, freeze["models"]))
    passes = {arm: {precision: 0 for precision in ("fp32", "q8")} for arm in ARMS}
    for trial in trials:
        for precision in passes[trial["arm"]]:
            rate = trial["scores"][precision]["validation"]["order_invariant_exact"]
            passes[trial["arm"]][precision] += rate["correct"] / rate["total"] >= RELIABLE_RATE
    reliable = [arm for arm in ARMS[1:] if all(count == len(SEEDS) for count in passes[arm].values())]
    write(root / "summary.json", dict(plan=plan, oracle=oracle, trials=trials,
                                      passes=passes, reliable_arms=reliable,
                                      primary_task="retrieval" if reliable else "character"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "assess"))
    parser.add_argument("engine", type=Path)
    parser.add_argument("parity_engine", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    configure_torch()
    (train if args.phase == "train" else assess)(args)


if __name__ == "__main__":
    main()
