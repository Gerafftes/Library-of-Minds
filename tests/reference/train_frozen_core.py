"""Fit the Phase 7.1 reference models on John's paired FP32 training schedule."""

import argparse
from functools import partial
import hashlib
from itertools import permutations
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

from generate_babel_reference import ADDRESS_BYTES, MAGIC, decode, identity
from generator import generate_text, hash_weights
from model import CONTEXT_LENGTH, VOCAB_SIZE, create_model
from train_reference import save_fp32

ROOT = Path(__file__).resolve().parents[2]
REFERENCE_COMMIT = "3fec7fc252f40e00dcd262d7f8e61f34369c83d0"
JOHN_POST = "https://discuss.huggingface.co/t/library-of-minds-a-library-of-babel-for-untrained-transformers/193117/3"
SEEDS = (226, 7, 73, 733, 7333, 73333)
TASKS = ("retrieve", "copy")
ARMS = ("untrained", "output_only", "frozen_core", "no_core", "full")
PAIR_DELTA_THRESHOLD = 0.05
STEPS, BATCH, LR = 600, 64, 0.003
TORCH_SEED = 0
HEAD = frozenset(("byte_head.weight", "byte_head.bias"))
INTERFACE = HEAD | {"token_embedding.weight", "position_embedding.weight"}
ARM_PARAMETERS = {"untrained": frozenset(), "output_only": HEAD, "frozen_core": INTERFACE,
                  "no_core": INTERFACE, "quantized_core": INTERFACE}
TRAINABLE_COUNTS = dict(untrained=0, output_only=16640, frozen_core=41216, no_core=41216,
                        full=108288, quantized_core=41216)
TAGS = {"train": (0x1000, 0x1100), "seen": (0x1000, 0x1020),
        "john": (0x2000, 0x2020), "validation": (0x3000, 0x3020), "fresh": (0x4000, 0x4020)}


def make_bank(task, partition, alphabet="ABCD", separators="|=", moved=False):
    left, right = separators
    rows = []
    for tag in range(*TAGS[partition]):
        tag = f"{tag:04x}"
        if task == "copy":
            for value in alphabet:
                digits, character = (value + tag[1:], tag[0]) if moved else (tag, value)
                rows.append(dict(prompt=f"e{digits}{left}{character}{right}", target=ord(value)))
        else:
            for a, b in permutations(alphabet, 2):
                records = f"b{b}a{a}" if moved else f"a{a}b{b}"
                for key, value in (("a", a), ("b", b)):
                    rows.append(dict(prompt=f"r{tag}{left}{records}?{key}{right}",
                                     target=ord(value), first_value=ord(records[1])))
    return dict(alphabet=alphabet, paired=task == "retrieve", rows=rows)


def task_banks(task):
    banks = {name: make_bank(task, name) for name in ("train", "seen", "validation")}
    for partition in ("john", "fresh"):
        banks[f"{partition}_base"] = make_bank(task, partition)
        banks[f"{partition}_delimiters"] = make_bank(task, partition, separators="[]")
        banks[f"{partition}_symbols"] = make_bank(task, partition, alphabet="WXYZ")
    banks["john_both"] = make_bank(task, "john", alphabet="WXYZ", separators="[]")
    banks["fresh_position"] = make_bank(task, "fresh", moved=True)
    seen = set()
    for name, bank in banks.items():
        prompts = {row["prompt"] for row in bank["rows"]}
        assert len(prompts) == len(bank["rows"])
        if name == "seen":
            assert prompts <= seen
        else:
            assert seen.isdisjoint(prompts), name
            seen.update(prompts)
    return banks


def tensor_inputs(bank):
    return torch.tensor([list(row["prompt"].encode("ascii")) for row in bank["rows"]])


def logits_no_core(model, tokens):
    positions = torch.arange(tokens.shape[1], device=tokens.device)
    hidden = model.token_embedding(tokens) + model.position_embedding(positions)
    return model.byte_head(model.blocks.norm(hidden))


def forward_for(model, arm):
    return partial(logits_no_core, model) if arm == "no_core" else model


def configure_torch():
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.manual_seed(TORCH_SEED)


@torch.inference_mode()
def preflight():
    fixture_path = ROOT / "tests/fixtures/python-reference.json"
    fixture = json.loads(fixture_path.read_text())
    for case in fixture["cases"]:
        model = create_model(case["address"])
        assert hash_weights(model) == case["hash"]
        for sample in case["generations"]:
            actual = generate_text(model, sample["prompt"], sample["count"], valid_utf8=sample["valid_utf8"])
            assert actual.hex() == sample["bytes_hex"], (case["address"], sample["prompt"])
        for sample in case["forward"]:
            actual = model(torch.tensor([sample["tokens"]]))[0]
            torch.testing.assert_close(actual, torch.tensor(sample["logits"]), atol=2e-5, rtol=2e-5)
    return {str(path.relative_to(ROOT)): sha256(path.read_bytes())
            for path in (fixture_path, ROOT / "tests/reference/model.py")}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def frozen_checksums(model):
    return {name: sha256(value.detach().numpy().astype("<f4", copy=False).tobytes())
            for name, value in model.named_parameters() if not value.requires_grad}


def json_bytes(data):
    return (json.dumps(data, ensure_ascii=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def write_shared(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Different experiment data already exists at {path}")
    else:
        path.write_bytes(data)


def train_steps(forward, optimizer, inputs, labels, indices):
    losses = []
    for update, batch in enumerate(torch.from_numpy(indices), start=1):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(forward(inputs[batch])[:, -1], labels[batch])
        loss.backward()
        optimizer.step()
        if update % 100 == 0:
            losses.append([update, loss.detach().item()])
    return losses


def train_arm(path, task, seed, arm, inputs, labels, indices, context, *, experiment="phase-7.1"):
    model = create_model(seed)
    assert next(model.parameters()).dtype == torch.float32
    total = sum(p.numel() for p in model.parameters())
    assert total == ADDRESS_BYTES and (CONTEXT_LENGTH, VOCAB_SIZE) == (128, 256)
    names = {name for name, _ in model.named_parameters()}
    assert INTERFACE <= names and {"blocks.norm.weight", "blocks.norm.bias"} <= names
    trainable = names if arm == "full" else ARM_PARAMETERS[arm]
    seed_hash = hash_weights(model)
    q8_source = None
    if arm == "quantized_core":
        data = (path.parent / "untrained/model.babel").read_bytes()
        address = data[len(MAGIC):-32]
        q8_source = identity(address)
        assert len(address) == ADDRESS_BYTES and data == MAGIC + address + bytes.fromhex(q8_source)
        decoded = decode(address)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name not in trainable:
                    parameter.copy_(decoded.get_parameter(name))

    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in trainable)
    parameters = [p for p in model.parameters() if p.requires_grad]
    count = sum(p.numel() for p in parameters)
    assert count == TRAINABLE_COUNTS[arm]
    before = frozen_checksums(model)
    initial_hash = hash_weights(model)
    losses = []
    start = time.perf_counter()
    if parameters:
        optimizer = torch.optim.AdamW(parameters, lr=LR)
        forward = forward_for(model.train(), arm)
        losses = train_steps(forward, optimizer, inputs, labels, indices)
    seconds = time.perf_counter() - start if parameters else 0.0
    after = frozen_checksums(model)
    assert before == after, (task, seed, arm)

    stage = {"untrained": "untrained", "no_core": "trained-no-core"}.get(arm, "trained")
    family = "baseline" if arm == "untrained" else {"copy": "character", "retrieve": "copy"}[task]
    path.mkdir(parents=True)
    weight_hash = save_fp32(path / "model.safetensors", model, family, stage, experiment=experiment,
                            task=task, variant=arm, initialization_seed=str(seed),
                            git_commit=context["git_commit"])
    assert (weight_hash != initial_hash) == bool(parameters)
    metadata = dict(context, task=task, variant=arm, stage=stage, initialization_seed=seed,
                    minibatch_seed=seed + 9000, optimizer="AdamW" if parameters else None,
                    steps=len(indices) if parameters else 0, batch_size=indices.shape[1], learning_rate=LR,
                    adamw_defaults=dict(betas=[0.9, 0.999], eps=1e-8, weight_decay=0.01),
                    trainable_tensors=sorted(trainable), trainable_count=count, frozen_count=total-count,
                    frozen_before=before, frozen_after=after, seed_weight_hash=seed_hash,
                    initial_weight_hash=initial_hash, fp32_weight_hash=weight_hash,
                    quantized_core_source=q8_source, seconds=seconds, losses=losses)
    (path / "training.json").write_bytes(json_bytes(metadata))
    print(f"{task:8} {seed:5} {arm:15} {seconds:.2f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--quantized-core", action="store_true", help="Use the frozen validation decision.")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Initialization seeds must be distinct.")
    output = args.output
    configure_torch()
    source_hashes = preflight()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    (output / "datasets").mkdir(parents=True, exist_ok=True)
    tasks, arms = TASKS, ARMS
    if args.quantized_core:
        tasks = json.loads((output / "adaptation.json").read_text())["tasks_to_adapt"]
        arms = ("quantized_core",)
    for task in tasks:
        banks = task_banks(task)
        data = json_bytes(banks)
        write_shared(output / "datasets" / f"{task}.json", data)
        inputs = tensor_inputs(banks["train"])
        labels = torch.tensor([row["target"] for row in banks["train"]["rows"]])
        for seed in args.seeds:
            indices = np.random.default_rng(seed + 9000).integers(len(labels), size=(STEPS, BATCH))
            directory = output / task / str(seed)
            directory.mkdir(parents=True, exist_ok=True)
            if not (directory / "minibatches.npy").exists():
                np.save(directory / "minibatches.npy", indices.astype("<i8", copy=False), allow_pickle=False)
            assert np.array_equal(np.load(directory / "minibatches.npy", allow_pickle=False), indices)
            context = dict(git_commit=commit, reference_commit=REFERENCE_COMMIT, source_hashes=source_hashes,
                           source=JOHN_POST, python=platform.python_version(), torch=torch.__version__,
                           numpy=np.__version__, host=platform.platform(), device="CPU", threads=2,
                           precision="FP32", parameter_count=ADDRESS_BYTES, vocabulary=VOCAB_SIZE,
                           context_length=CONTEXT_LENGTH, pytorch_seed=TORCH_SEED,
                           dataset_seed=None, tag_ranges=TAGS, task_dataset_sha256=sha256(data),
                           minibatches_sha256=sha256((directory / "minibatches.npy").read_bytes()))
            for arm in arms:
                path = directory / arm
                if path.exists():
                    raise FileExistsError(path)
                train_arm(path, task, seed, arm, inputs, labels, indices, context)


if __name__ == "__main__":
    main()
