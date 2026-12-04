"""Rebuild Phase 5 Q8 fixtures with independent NumPy and integer reference arithmetic."""

import json
import math
from pathlib import Path

import numpy as np
import torch

from generate_babel_reference import ADDRESS_BYTES, MASK, identity, quantize, scale_for, seeded_address
from model import create_model

MASK_SEED = 0x7370617273652D31
PARENT_PATTERN = [-128, -127, -3, -1, 0, 1, 126, 127]


def structured_address(distribution, seed, parameters):
    rng = np.random.default_rng(seed)
    if distribution == "uniform":
        return rng.bit_generator.random_raw(ADDRESS_BYTES // 8).astype("<u8").tobytes()
    if distribution == "seeded":
        return seeded_address(seed, 0)
    if distribution == "v1":
        return quantize(seed)[0]

    layer_specific = distribution == "layer_specific"
    mask_rng = np.random.PCG64(seed ^ MASK_SEED)
    raw = bytearray()
    for name, shape in parameters:
        if name.endswith("bias"):
            sigma = 0.005 if ".norm" in name else 0.01
            values = rng.normal(0.0, sigma, size=shape) if layer_specific else np.zeros(shape)
        elif ".norm" in name:
            values = np.ones(shape, dtype=np.float32)
            if layer_specific:
                values += rng.normal(0.0, 0.04, size=shape).astype(np.float32)
        elif name.endswith("embedding.weight"):
            values = rng.normal(0.0, 0.012 if layer_specific else 0.02, size=shape)
        elif not layer_specific:
            values = rng.normal(0.0, math.sqrt(2.0 / sum(shape)), size=shape)
        elif "self_attn" in name:
            bound = 0.75 * math.sqrt(3.0 / shape[1])
            values = rng.uniform(-bound, bound, size=shape)
        elif ".linear" in name:
            values = rng.normal(0.0, math.sqrt(1.0 / shape[1]), size=shape)
        else:
            bound = math.sqrt(1.0 / shape[1])
            values = rng.uniform(-bound, bound, size=shape)

        codes = np.rint(values.astype(np.float32) / scale_for(name)).clip(-128, 127).astype(np.int8)
        if distribution == "sparse" and len(shape) == 2:
            words = mask_rng.random_raw((codes.size + 31) // 32)
            pairs = (words[:, None] >> (2 * np.arange(32, dtype=np.uint64))) & 3
            codes.flat[pairs.ravel()[:codes.size] != 0] = 0
        raw.extend(codes.tobytes())
    return bytes(raw)


def draws(seed):
    while True:
        seed = (seed + 0x9E3779B97F4A7C15) & MASK
        value = seed
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK
        yield value ^ (value >> 31)


def below(stream, bound):
    threshold = 2**64 % bound
    return next(value for value in stream if value >= threshold) % bound


def mutation_reference(parent, seed, method, count, strength):
    stream = draws(seed)
    positions = list(range(ADDRESS_BYTES - 256, ADDRESS_BYTES))
    if method == "sparsity":
        positions = [pos for pos in positions if 0 < abs(int(parent[pos])) <= strength]
    if count == len(positions):
        ranks = range(count)
    else:
        ranks = set()
        for end in range(len(positions) - count, len(positions)):
            rank = below(stream, end + 1)
            ranks.add(end if rank in ranks else rank)
    changes = []
    child = parent.copy()
    for rank in sorted(ranks):
        index = positions[rank]
        before = int(parent[index])
        after = 0
        if method != "sparsity":
            magnitude = 1 + below(stream, strength)
            delta = magnitude if below(stream, 2) else -magnitude
            after = max(-128, min(127, before + delta))
            if after == before:
                after = max(-128, min(127, before - delta))
        child[index] = after
        changes.append(dict(index=index, before=before, after=after))
    return dict(seed=str(seed), config=dict(method=method, rate=1.0, strength=strength,
                max_changes=count, tensors=["byte_head.bias"]), changes=changes,
                child_id=identity(child.tobytes()))


def main():
    torch.set_num_threads(1)
    parameters = [(name, tuple(param.shape)) for name, param in create_model(0).named_parameters()]
    generators = [dict(distribution=distribution, seed=str(MASK),
                       model_id=identity(structured_address(distribution, MASK, parameters)))
                  for distribution in ("uniform", "seeded", "architecture_aware", "sparse", "layer_specific", "v1")]
    parent = np.tile(np.array(PARENT_PATTERN, dtype=np.int8), ADDRESS_BYTES // len(PARENT_PATTERN))
    mutations = [mutation_reference(parent, MASK, "multiple", 16, 8),
                 mutation_reference(parent, 9, "single", 1, 255),
                 mutation_reference(parent, 71, "sparsity", 5, 3)]
    result = dict(generators=generators, parent_pattern=PARENT_PATTERN, parent_id=identity(parent.tobytes()),
                  mutations=mutations)
    path = Path(__file__).parent.parent / "fixtures" / "weight-reference.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
