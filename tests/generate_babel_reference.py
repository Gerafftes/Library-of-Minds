"""Produce Q8 fixtures with independent NumPy decoding and PyTorch inference."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generator import generate_text, hash_weights
from model import create_model
from generate_search_reference import log_probability

ADDRESS_BYTES = 108_288
MAGIC = b"LOM-BABEL-Q8-V1\0"
MASK = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15


def scale_for(name):
    if name.endswith("embedding.weight"):
        return 2.0 ** -10
    if ".norm" in name and name.endswith(".weight"):
        return 2.0 ** -6
    return 2.0 ** -8


def seeded_address(seed, index):
    raw = bytearray(ADDRESS_BYTES)
    for word in range(ADDRESS_BYTES // 8):
        x = (seed + GAMMA * (index * (ADDRESS_BYTES // 8) + word + 1)) & MASK
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
        struct.pack_into("<Q", raw, word * 8, x ^ (x >> 31))
    return bytes(raw)


def quantize(seed):
    raw = bytearray()
    errors = []
    saturated = 0
    for name, parameter in create_model(seed).named_parameters():
        scale = scale_for(name)
        values = parameter.detach().numpy().astype(np.float64).ravel()
        rounded = np.rint(values / scale)
        saturated += int(np.count_nonzero((rounded < -128) | (rounded > 127)))
        quantized = rounded.clip(-128, 127).astype(np.int8)
        raw.extend(quantized.tobytes())
        errors.append(np.abs(values - quantized * scale))
    errors = np.concatenate(errors)
    return bytes(raw), dict(mae=float(np.mean(errors)), rmse=float(np.sqrt(np.mean(errors ** 2))),
                            max_abs_error=float(np.max(errors)), saturated=saturated)


def decode(raw):
    assert len(raw) == ADDRESS_BYTES
    codes = np.frombuffer(raw, dtype=np.int8)
    model = create_model(0)
    offset = 0
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            end = offset + parameter.numel()
            values = codes[offset:end].astype(np.float32) * np.float32(scale_for(name))
            parameter.copy_(torch.from_numpy(values.reshape(tuple(parameter.shape))))
            offset = end
    assert offset == ADDRESS_BYTES
    return model


def identity(raw):
    return hashlib.sha256(MAGIC + raw).hexdigest()


def sample(kind, raw, **metadata):
    model = decode(raw)
    tokens = [0, 65, 195, 164, 255]
    with torch.inference_mode():
        logits = model(torch.tensor([tokens]))[0, -1].tolist()
    greedy = generate_text(model, "Babel", 6)
    return dict(kind=kind, model_id=identity(raw), weight_hash=hash_weights(model),
                tokens=tokens, logits=logits, generated_bytes=list(greedy), **metadata)


def search_cases():
    exact_start = bytearray(ADDRESS_BYTES)
    # The final tensor is byte_head.bias. A positive code at byte 0x34
    # makes this explicit fixture emit that byte with the other tensors zero.
    exact_start[-256 + 0x34] = 127
    cases = [
        ("exact", "sequential", [bytes([index]) + exact_start[1:] for index in range(4)], "4"),
        ("probability", "random", [seeded_address(MASK, i) for i in range(5)], "é!"),
    ]
    result = []
    for mode, strategy, addresses, target in cases:
        prompt = "What is 2+2?" if mode == "exact" else "ä" + "x" * 127
        target_bytes = target.encode("utf-8")
        candidates = []
        for position, raw in enumerate(addresses, 1):
            model = decode(raw)
            greedy = generate_text(model, prompt, len(target_bytes))
            score = log_probability(model, prompt, target_bytes) if mode == "probability" else None
            candidates.append(dict(address=identity(raw), position=position,
                                   weight_hash=hash_weights(model), generated_bytes=list(greedy),
                                   exact_match=greedy == target_bytes, total_log_probability=score))
        result.append(dict(mode=mode, strategy=strategy, prompt=prompt, target=target, max_results=2,
                           candidates=candidates))
    return result


def audit():
    seeds = [*range(124), 2**32, 829173624, 2**63, 2**64 - 1]
    groups = defaultdict(lambda: [0, 0.0, 0, 0.0])
    for seed in seeds:
        for name, parameter in create_model(seed).named_parameters():
            scale = scale_for(name)
            kind = ("embedding" if scale == 2.0 ** -10 else "layernorm" if scale == 2.0 ** -6
                    else "bias" if name.endswith(".bias") else "matrix")
            values = parameter.detach().numpy().astype(np.float64)
            codes = np.rint(values / scale)
            errors = values - codes.clip(-128, 127) * scale
            totals = groups[kind]
            totals[0] += values.size
            totals[1] = max(totals[1], float(np.max(np.abs(values))))
            totals[2] += int(np.count_nonzero((codes < -128) | (codes > 127)))
            totals[3] += float(np.sum(errors ** 2))
    return {kind: dict(samples=count, max_abs=maximum, saturated=clipped, rmse=(squared / count) ** .5)
            for kind, (count, maximum, clipped, squared) in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="Print the 128-seed scale audit instead of fixtures.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.audit:
        print(json.dumps(audit(), indent=2))
        return
    models = [
        sample("zero", bytes(ADDRESS_BYTES)),
        sample("maximum", bytes([255]) * ADDRESS_BYTES),
        sample("minimum-weights", bytes([128]) * ADDRESS_BYTES),
        sample("pattern", bytes(range(256)) * (ADDRESS_BYTES // 256)),
        sample("seeded", seeded_address(MASK, 0), seed=str(MASK), index=0),
    ]
    for seed in (226, MASK):
        raw, conversion = quantize(seed)
        models.append(sample("converted", raw, seed=str(seed), conversion=conversion))
    path = Path(__file__).with_name("fixtures") / "babel-reference.json"
    path.write_text(json.dumps(dict(models=models, searches=search_cases()), ensure_ascii=False,
                               separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
