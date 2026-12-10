"""Run the native Phase 7.1 assessment and check its FP32 logits against PyTorch."""

import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import torch

from evaluate_reference import import_model
from train_frozen_core import (ARMS, ARM_PARAMETERS, PAIR_DELTA_THRESHOLD, ROOT, SEEDS,
                               TASKS, TRAINABLE_COUNTS, configure_torch, forward_for,
                               frozen_checksums, json_bytes, sha256, tensor_inputs, write_shared)

ASSESSMENT = ("john_base", "john_delimiters", "john_symbols", "john_both", "seen",
              "fresh_base", "fresh_delimiters", "fresh_position", "fresh_symbols")
FP32_ATOL = 0.0002


def load_json(path):
    return json.loads(path.read_text())


def run_dir(output, task, seed, arm):
    return output / task / str(seed) / arm


def native_report(engine, output, task, seed, arm, phase):
    path = run_dir(output, task, seed, arm)
    dataset = output / "datasets" / f"{task}.json"
    training = load_json(path / "training.json")
    assert (training["task"], training["initialization_seed"], training["variant"]) == (task, seed, arm)
    assert training["task_dataset_sha256"] == sha256(dataset.read_bytes())
    assert training["minibatches_sha256"] == sha256((path.parent / "minibatches.npy").read_bytes())
    assert training["frozen_before"] == training["frozen_after"]
    banks = ("validation",) if phase == "validation" else ASSESSMENT
    result_path = path / phase / "report.json"
    if not result_path.exists():
        subprocess.run([engine, arm, path, dataset, phase, *banks], check=True)
    report = load_json(result_path)
    assert set(report["banks"]) == set(banks)
    assert report["provenance"]["fp32_weight_hash"] == training["fp32_weight_hash"]
    assert report["provenance"]["stage"] == training["stage"]
    assert (report["q8"] is None) == (arm == "no_core")
    return training, report


def validation(engine, output, seeds):
    deltas = []
    for task in TASKS:
        for seed in seeds:
            for arm in ARMS:
                _, report = native_report(engine, output, task, seed, arm, "validation")
                bank = report["banks"]["validation"]
                fp32, q8 = bank["fp32"], bank["q8"]
                if arm == "frozen_core":
                    exact = (fp32["exact"] - q8["exact"]) / fp32["rows"]
                    pair = ((fp32["pairs"]["both_correct"] - q8["pairs"]["both_correct"])
                            / fp32["pairs"]["count"] if fp32["pairs"] else None)
                    deltas.append(dict(task=task, seed=seed, exact_drop=exact, pair_drop=pair))
                q8_exact = f"{q8['exact']}/{q8['rows']}" if q8 else "—"
                print(f"{task:8} {seed:5} {arm:15} {fp32['exact']}/{fp32['rows']} {q8_exact}", flush=True)
    if set(seeds) == set(SEEDS):
        tasks = [task for task in TASKS if any(
            d["task"] == task and max(d["exact_drop"], d["pair_drop"] or 0) > PAIR_DELTA_THRESHOLD
            for d in deltas)]
        decision = dict(bank="validation", threshold=PAIR_DELTA_THRESHOLD, metric="absolute_drop",
                        frozen_core_paired_deltas=deltas, tasks_to_adapt=tasks)
        write_shared(output / "adaptation.json", json_bytes(decision))


@torch.inference_mode()
def pytorch_parity(path, datasets, training, report):
    model, identity = import_model(path / "model.safetensors")
    assert identity == "fp32:" + training["fp32_weight_hash"]
    arm = training["variant"]
    trainable = set(dict(model.named_parameters())) if arm == "full" else ARM_PARAMETERS[arm]
    assert sorted(trainable) == training["trainable_tensors"]
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in trainable)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert count == training["trainable_count"] == TRAINABLE_COUNTS[arm]
    assert frozen_checksums(model) == training["frozen_after"]
    forward = forward_for(model, arm)
    result = {}
    for phase in ("validation", "assessment"):
        metrics = report if phase == "assessment" else load_json(path / phase / "report.json")
        for name, bank in metrics["banks"].items():
            native = np.fromfile(path / phase / f"{name}.fp32.f32le", dtype="<f4").reshape(-1, 256)
            batches = tensor_inputs(datasets[name]).split(256)
            pytorch = torch.cat([forward(batch)[:, -1] for batch in batches]).numpy()
            assert native.shape == pytorch.shape
            max_error = float(np.abs(native - pytorch).max())
            assert max_error <= FP32_ATOL, (path, name, max_error)
            p, n = pytorch.argmax(axis=1), native.argmax(axis=1)
            assert n.tolist() == bank["fp32"]["predictions"]
            differences = []
            for i in np.flatnonzero(p != n):
                gap = float(native[i, n[i]] - native[i, p[i]])
                assert gap <= 2 * FP32_ATOL, (path, name, i, gap)
                differences.append(dict(row=int(i), pytorch=int(p[i]), rust=int(n[i]), native_gap=gap))
            result[name] = dict(rows=len(n), max_abs_logit_error=max_error, predictions_differ=differences)
    write_shared(path / "pytorch-parity.json", json_bytes(result))
    return result


def environment(engine):
    info = dict(os=platform.platform(), cpu_threads=2, native_inference_threads=1,
                engine_binary_sha256=sha256(engine.read_bytes()),
                rustc=subprocess.check_output(["rustc", "--version"], text=True).strip(),
                evaluation_git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                               cwd=ROOT, text=True).strip())
    if platform.system() == "Darwin":
        hardware = json.loads(subprocess.check_output(["system_profiler", "SPHardwareDataType", "-json"]))
        keys = ("machine_model", "chip_type", "physical_memory", "number_processors")
        info["hardware"] = {key: hardware["SPHardwareDataType"][0].get(key) for key in keys}
    return info


def assess(engine, output):
    decision = load_json(output / "adaptation.json")
    trials = []
    configure_torch()
    for task in TASKS:
        arms = (*ARMS, "quantized_core") if task in decision["tasks_to_adapt"] else ARMS
        datasets = load_json(output / "datasets" / f"{task}.json")
        for seed in SEEDS:
            for arm in arms:
                # Materialize validation for the optional arm before starting held-out evaluation.
                native_report(engine, output, task, seed, arm, "validation")
                training, report = native_report(engine, output, task, seed, arm, "assessment")
                path = run_dir(output, task, seed, arm)
                parity = pytorch_parity(path, datasets, training, report)
                q8 = report["q8"]
                trial = dict(task=task, seed=seed, variant=arm, stage=training["stage"],
                             fp32_weight_hash=training["fp32_weight_hash"], training_seconds=training["seconds"],
                             trainable_count=training["trainable_count"], frozen_count=training["frozen_count"],
                             q8_id=q8["model_id"] if q8 else None, saturated=q8["saturated"] if q8 else None,
                             pytorch_max_abs_logit_error=max(p["max_abs_logit_error"] for p in parity.values()),
                             pytorch_greedy_differences=sum(len(p["predictions_differ"]) for p in parity.values()),
                             banks=report["banks"])
                for bank in trial["banks"].values():
                    for precision in ("fp32", "q8"):
                        if bank[precision]:
                            del bank[precision]["predictions"]
                trials.append(trial)
                b = trial["banks"]["john_base"]
                print(f"{task:8} {seed:5} {arm:15} {b['fp32']['exact']}/{b['fp32']['rows']}", flush=True)
    write_shared(output / "summary.json", json_bytes(dict(environment=environment(engine), trials=trials)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("phase", choices=("validation", "assessment"))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    if args.phase == "validation":
        validation(args.engine.resolve(), args.output, args.seeds)
    else:
        if set(args.seeds) != set(SEEDS):
            parser.error("The assessment uses the entire cohort.")
        assess(args.engine.resolve(), args.output)


if __name__ == "__main__":
    main()
