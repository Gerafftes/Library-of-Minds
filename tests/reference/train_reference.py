"""Train five byte-transformer references on the Rust generator's training bank."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import random
import struct
import subprocess
import time

import torch
from torch.nn import functional as F
from torch.func import functional_call

from model import create_model
from generator import hash_weights
from generate_babel_reference import ADDRESS_BYTES, MAGIC, decode, identity, scale_for

FAMILIES = ("character", "copy", "pattern", "arithmetic", "logic")
FORMAT = "library-of-minds-reference-fp32-v1"
INIT_SEED = 226
BATCH_SEED = 6301
TRAIN_SEED = 6101
VALIDATION_SEED = 6201
ROUNDS = 64
STEPS = 1000
ARITHMETIC_STEPS = 4000
QAT_STEPS = 400
BATCH = 48
LR = 0.003


def rust(engine, command, *args):
    return json.loads(subprocess.check_output([engine, command, *args]))


def spec(family, partition, seed, rounds):
    return json.dumps(dict(family=family, partition=partition, seed=seed, rounds=rounds))


def dataset(engine, family, partition, seed, rounds):
    table = rust(engine, "dataset", spec(family, partition, seed, rounds))
    return [(bytes(t["prompt"], "ascii"), bytes(t["target"], "ascii")) for t in table]


def save_fp32(path, model, family, stage, **provenance):
    weight_hash = hash_weights(model)
    header = {"__metadata__": dict(provenance, format=FORMAT, family=family, stage=stage,
                                   sha256=weight_hash)}
    payload = bytearray()
    for name, parameter in model.named_parameters():
        values = parameter.detach().numpy().astype("<f4", copy=False).tobytes()
        header[name] = dict(dtype="F32", shape=list(parameter.shape),
                            data_offsets=[len(payload), len(payload) + len(values)])
        payload.extend(values)
    assert len(payload) == ADDRESS_BYTES * 4
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)
    return weight_hash


def save_q8(path, model):
    codes = bytearray()
    saturated = 0
    squared_error = 0.0
    for name, parameter in model.named_parameters():
        scale = scale_for(name)
        rounded = (parameter.detach() / scale).round()
        bounded = rounded.clamp(-128, 127)
        saturated += int((rounded != bounded).sum())
        squared_error += float((parameter.detach() - bounded * scale).square().sum())
        codes.extend(bounded.to(torch.int8).numpy().tobytes())
    assert len(codes) == ADDRESS_BYTES
    model_id = identity(codes)
    path.write_bytes(MAGIC + codes + bytes.fromhex(model_id))
    return dict(model_id=model_id, saturated=saturated, rmse=(squared_error / len(codes)) ** 0.5)


def tensors(rows):
    width = max(len(prompt) + len(target) - 1 for prompt, target in rows)
    inputs = torch.zeros((len(rows), width), dtype=torch.long)
    labels = torch.full_like(inputs, -100)
    for i, (prompt, target) in enumerate(rows):
        seq = prompt + target
        inputs[i, :len(seq) - 1] = torch.tensor(list(seq[:-1]))
        labels[i, len(prompt) - 1:len(seq) - 1] = torch.tensor(list(target))
    return inputs, labels


def train(model, rows, steps, seed, *, qat=False):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR / (4 if qat else 1))
    inputs, labels = tensors(rows)
    generator = torch.Generator().manual_seed(seed)
    losses = []
    start = time.perf_counter()
    for step in range(steps):
        indices = torch.randint(len(rows), (BATCH,), generator=generator)
        x, y = inputs[indices], labels[indices]
        if qat:
            params = {}
            for name, parameter in model.named_parameters():
                scale = scale_for(name)
                rounded = (parameter / scale).round().clamp(-128, 127) * scale
                params[name] = parameter + (rounded - parameter).detach()
            logits = functional_call(model, params, (x,))
        else:
            logits = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (step + 1) % 100 == 0:
            losses.append([step + 1, float(loss.detach())])
    model.eval()
    return dict(steps=steps, batches=steps, examples=steps * BATCH,
                seconds=time.perf_counter() - start, learning_rate=LR / (4 if qat else 1), losses=losses)


@torch.inference_mode()
def greedy(model, rows):
    """Batch equal prompt/target shapes and feed back the model's actual bytes."""
    groups = {}
    for i, (prompt, target) in enumerate(rows):
        groups.setdefault((len(prompt), len(target)), []).append((i, prompt))
    answers = [None] * len(rows)
    for (_, length), group in groups.items():
        for offset in range(0, len(group), 64):
            batch = group[offset:offset + 64]
            tokens = torch.tensor([list(prompt) for _, prompt in batch])
            out = []
            for _ in range(length):
                next_byte = model(tokens)[:, -1, :].argmax(dim=-1, keepdim=True)
                out.append(next_byte)
                tokens = torch.cat((tokens, next_byte), dim=1)
            for (i, _), answer in zip(batch, torch.cat(out, dim=1).tolist()):
                answers[i] = bytes(answer)
    return answers


def exact(model, rows):
    return sum(output == target for output, (_, target) in zip(greedy(model, rows), rows)) / len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(BATCH_SEED)
    random.seed(BATCH_SEED)
    manifest = dict(format=FORMAT, generator="partitioned-byte-tasks-v2", torch=torch.__version__,
                    host=platform.platform(), device="CPU, one thread", optimizer="AdamW",
                    initialization_seed=INIT_SEED, batch_seed=BATCH_SEED, batch_size=BATCH,
                    training_seed=TRAIN_SEED, validation_seed=VALIDATION_SEED, models={})
    # RP comparisons are reserved for all three main stages, a possible QAT, and all three independent splits.
    comparisons = len(FAMILIES) * 4 * 3
    for family in FAMILIES:
        rust(args.engine, "preflight", spec(family, "validation", VALIDATION_SEED, ROUNDS), str(comparisons))
        training = dataset(args.engine, family, "train", TRAIN_SEED, 256)
        validation = dataset(args.engine, family, "validation", VALIDATION_SEED, ROUNDS)
        assert len({p for p, _ in training + validation}) == len(training) + len(validation)
        model = create_model(INIT_SEED)
        assert sum(p.numel() for p in model.parameters()) == ADDRESS_BYTES
        initial_hash = save_fp32(args.output / "untrained.safetensors", model, "baseline", "untrained")
        steps = ARITHMETIC_STEPS if family == "arithmetic" else STEPS
        run = train(model, training, steps, BATCH_SEED)
        trained_hash = save_fp32(args.output / f"{family}.safetensors", model, family, "trained")
        q8_path = args.output / f"{family}.babel"
        q8 = save_q8(q8_path, model)
        fp32_exact = exact(model, validation)
        q8_exact = exact(decode(q8_path.read_bytes()[len(MAGIC):-32]), validation)
        run.update(train_tasks=len(training), fp32_weight_hash=trained_hash, q8=q8,
                   training_sha256=hashlib.sha256(repr(training).encode()).hexdigest(),
                   validation_fp32=fp32_exact, validation_q8=q8_exact)
        # Decide using validation only, before reserving or evaluating any held-out answers.
        if fp32_exact - q8_exact > 0.05:
            qat = train(model, training, QAT_STEPS, BATCH_SEED + 1, qat=True)
            qat["fp32_weight_hash"] = save_fp32(args.output / f"{family}-qat.safetensors", model, family, "qat")
            qat_path = args.output / f"{family}-qat.babel"
            qat["q8"] = save_q8(qat_path, model)
            qat["validation_q8"] = exact(decode(qat_path.read_bytes()[len(MAGIC):-32]), validation)
            run["qat"] = qat
        manifest["models"][family] = run
        manifest["untrained_hash"] = initial_hash
        (args.output / "training.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"{family}: validation FP32 {fp32_exact:.3f}, Q8 {q8_exact:.3f} ({run['seconds']:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
