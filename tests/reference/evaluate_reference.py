"""Freeze reference finalists and evaluate FP32 and Q8 against independent byte tasks."""
import argparse
import json
from pathlib import Path
import struct
import time
from zipfile import ZipFile

import numpy as np
import torch

from model import create_model
from generator import hash_weights
from generate_babel_reference import MAGIC, decode, identity
from train_reference import FAMILIES, FORMAT, ROUNDS, greedy, rust, spec

PARTITIONS = {"validation": 6201, "interpolation": 6401, "extrapolation": 6501}
COMPARISONS = len(FAMILIES) * 4 * len(PARTITIONS)
PHASE5 = Path(__file__).resolve().parents[2] / "docs" / "results" / "phase5-character-study.zip"


def import_model(path):
    data = path.read_bytes()
    if data.startswith(MAGIC):
        raw = data[len(MAGIC):-32]
        model_id = identity(raw)
        assert data[-32:] == bytes.fromhex(model_id)
        return decode(raw), model_id
    length = struct.unpack_from("<Q", data)[0]
    header = json.loads(data[8:8 + length])
    metadata = header.pop("__metadata__")
    assert metadata["format"] == FORMAT
    model = create_model(0)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            tensor = header[name]
            start, end = tensor["data_offsets"]
            assert tensor["dtype"] == "F32" and tuple(tensor["shape"]) == parameter.shape
            array = np.frombuffer(data[8 + length + start:8 + length + end], dtype="<f4")
            parameter.copy_(torch.from_numpy(array.copy().reshape(parameter.shape)))
    weight_hash = hash_weights(model)
    assert weight_hash == metadata["sha256"]
    return model, "fp32:" + weight_hash


def published_prompts():
    def visit(value):
        if isinstance(value, dict):
            if isinstance(value.get("prompt"), str):
                yield value["prompt"]
            for item in value.values():
                yield from visit(item)
        elif isinstance(value, list):
            for item in value:
                yield from visit(item)
    with ZipFile(PHASE5) as archive:
        return {p for name in archive.namelist() if name.endswith(".json")
                for p in visit(json.loads(archive.read(name)))}


def save(file, value):
    with file.open("x") as stream:
        json.dump(value, stream, indent=None, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    torch.set_num_threads(1)
    manifest = json.loads((args.references / "training.json").read_text())
    finalists = {}
    seen = published_prompts()
    for family in FAMILIES:
        paths = {"untrained_fp32": "untrained.safetensors", "trained_fp32": f"{family}.safetensors",
                 "trained_q8": f"{family}.babel"}
        if "qat" in manifest["models"][family]:
            paths["qat_q8"] = f"{family}-qat.babel"
        finalists[family] = {stage: {"file": file, "id": import_model(args.references / file)[1]}
                             for stage, file in paths.items()}
    save(args.output / "frozen-design.json",
         dict(finalists=finalists, seeds=PARTITIONS, rounds=ROUNDS, comparisons=COMPARISONS,
              criterion="Strongest constant/random and shuffled control; both corrected bounds pass.",
              alpha=0.01 / COMPARISONS, training_seed=manifest["training_seed"]))
    tables = {}
    for family in FAMILIES:
        for partition, seed, rounds in [
            ("train", manifest["training_seed"], 256),
            ("discovery", 6301, 8),
            *((p, s, ROUNDS) for p, s in PARTITIONS.items()),
        ]:
            suite = spec(family, partition, seed, rounds)
            tasks = rust(args.engine, "dataset", suite)
            prompts = {t["prompt"] for t in tasks}
            if prompts & seen or len(prompts) != len(tasks):
                raise ValueError(f"{family}/{partition} repeats a studied prompt")
            seen.update(prompts)
            if partition in PARTITIONS:
                rust(args.engine, "preflight", suite, str(COMPARISONS))
                tables[family, partition] = (suite, [(t["prompt"].encode(), t["target"].encode()) for t in tasks])
    parity = []
    for family, stages in finalists.items():
        for stage, final in stages.items():
            path = args.references / final["file"]
            model, model_id = import_model(path)
            for partition in PARTITIONS:
                suite, rows = tables[family, partition]
                start = time.perf_counter()
                report = rust(args.engine, "reference", str(path), suite, str(COMPARISONS))
                assert report["profile"]["model_id"] == model_id
                answers = greedy(model, rows)
                exact_pytorch = sum(answer == target for answer, (_, target) in zip(answers, rows)) / len(rows)
                disagreements = []
                for i, (row, answer) in enumerate(zip(report["profile"]["examples"], answers, strict=True)):
                    if bytes(row["generated"]) != answer:
                        disagreements.append(dict(index=i, torch_answer=list(answer)))
                save(args.output / f"{family}-{stage}-{partition}.json",
                     dict(report=report, torch_exact=exact_pytorch, disagreements=disagreements,
                          elapsed_seconds=time.perf_counter() - start))
                prompt, target = rows[0]
                with torch.inference_mode():
                    logits = model(torch.tensor([list(prompt)]))[0, -1].tolist()
                result = rust(args.engine, "reference-parity", str(path), prompt.decode(), str(len(target)))
                error = max(abs(a - b) for a, b in zip(logits, result["logits"], strict=True))
                assert error < 0.0002, (family, stage, partition, error)
                if stage == "trained_fp32":
                    assert result["q8_id"] == stages["trained_q8"]["id"]
                if result["greedy"] == list(answers[0]):
                    parity.append(dict(file=final["file"], prompt=prompt.decode(), max_bytes=len(target),
                                       logits=logits, generated=list(answers[0]), rust_max_abs_error=error,
                                       model_id=model_id, q8_id=result.get("q8_id")))
            print(f"{family} {stage}: test complete", flush=True)
    save(args.output / "parity.json", parity)


if __name__ == "__main__":
    main()
