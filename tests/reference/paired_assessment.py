"""Evaluate the committed paired checkpoints on two fresh public banks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
import json
from pathlib import Path
import time
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from evaluate_reference import import_model
from generate_babel_reference import MAGIC, scale_for
from paired_reference import (
    BIN, ENGINE, FRESH, PLAN, RESULTS, ROOT, SEEDS, SLOTS,
    configure_torch, git, json_bytes, save, score, sha256, tensor_inputs, validation_ids,
)
from retrieval_references import command, parity, predict, rows


def verify_freeze(root, freeze):
    assert git("rev-parse", "--verify", f"{freeze}^{{commit}}").decode().strip() == freeze
    git("merge-base", "--is-ancestor", freeze, "HEAD")

    def committed(name):
        data = (root / name).read_bytes()
        assert git("show", f"{freeze}:{RESULTS.relative_to(ROOT) / name}") == data, name
        return data

    manifest = json.loads(committed("frozen-cohort.json"))
    proof = committed("preflight.json")
    assert manifest["preflight_sha256"] == sha256(proof)
    preflight = json.loads(proof)
    source = manifest["training_commit"]
    git("merge-base", "--is-ancestor", source, freeze)
    assert source != freeze and sha256(PLAN.read_bytes()) == preflight["protocol_sha256"]
    assert git("show", f"{source}:{PLAN.relative_to(ROOT)}") == PLAN.read_bytes()
    assert [r["seed"] for r in manifest["pairs"]] == list(SEEDS)
    cohort = []
    for pair in manifest["pairs"]:
        assert [x["slot"] for x in pair["checkpoints"]] == list(SLOTS)
        for record in pair["checkpoints"]:
            name = f"{pair['seed']}-{record['slot']}"
            for precision, suffix in (("fp32", ".safetensors"), ("q8", ".babel")):
                path = Path("checkpoints") / (name + suffix)
                data = committed(path)
                assert sha256(data) == record[precision + "_sha256"], path
                model, identity = import_model(root / path)
                if precision == "fp32":
                    assert identity == "fp32:" + record["fp32_weight_hash"]
                    codes = b"".join(np.rint(p.detach().numpy() / scale_for(k)).clip(-128, 127)
                                     .astype(np.int8).tobytes() for k, p in model.named_parameters())
                else:
                    assert identity == record["model_id"] and data[len(MAGIC):-32] == codes
                cohort.append((name + "-" + precision, model, identity, root / path))
    return preflight, cohort


def check_bank(bank, task, reservation):
    assert bank["version"] == "order-balanced-byte-tasks-v1" and reservation["seed"] == FRESH[task]
    assert bank["benchmark"] == task and bank["condition"] == "base" and bank["split"] == "validation"
    ids = [tag["id"] for tag in bank["tags"]]
    assert ids == validation_ids(reservation["seed"]) and sha256(json_bytes(ids)) == reservation["tag_ids_sha256"]
    for tag in bank["tags"]:
        prefix = "ABCD>ABCD;"
        if task == "character":
            expected = [(f"{prefix}e{tag['id']}|{v}=", ord(v)) for v in "ABCD"]
        else:
            expected = [(f"{prefix}r{tag['id']}|{records}?{query}=", ord(value))
                        for a, b in permutations("ABCD", 2)
                        for records in (f"a{a}b{b}", f"b{b}a{a}")
                        for query, value in (("a", a), ("b", b))]
        assert [(row["prompt"], row["target"]) for row in tag["rows"]] == expected
    return set(ids)


def assess(root, freeze):
    proof, cohort = verify_freeze(root, freeze)
    access = dict(freeze_commit=freeze, manifest_sha256=sha256((root / "frozen-cohort.json").read_bytes()),
                  engine_sha256=sha256(ENGINE.read_bytes()), parity_sha256=sha256((BIN / "guided_study").read_bytes()),
                  first_access_unix_ns=time.time_ns())
    with (root / "exposure.json").open("xb") as file:
        file.write(json_bytes(access))

    seen, inputs, controls, banks = set(), {}, {}, {}
    for task in FRESH:
        split = "fresh-" + task
        bank = command(ENGINE, "bank", split)
        ids = check_bank(bank, task, proof["fresh"][task])
        assert len(ids) == 1024 and ids.isdisjoint(seen)
        seen.update(ids)
        banks[task] = bank
        ordered = rows(bank)
        inputs[task] = ordered, tensor_inputs({"rows": ordered})
        oracle = command(ENGINE, "score", split, "oracle")
        assert oracle["tag_primary"] == [1.0] * 1024
        controls[task] = dict(oracle=oracle["metrics"], bank_sha256=sha256(json_bytes(bank)))
    fixed = command(ENGINE, "score", "fresh-retrieval", "fixed-position")
    assert fixed["tag_primary"] == [0.0] * 1024
    controls["retrieval"]["fixed_position"] = fixed["metrics"]
    print("Freeze, bank structure, tag commitments and fresh controls verified.", flush=True)

    def evaluate(item):
        name, model, identity, path = item
        records = {}
        for task, (ordered, tokens) in inputs.items():
            raw = predict(model, tokens)
            evidence = score("fresh-" + task, raw.tobytes())
            probe = parity(BIN / "guided_study", model, path, ordered, tokens, raw, identity)
            result = dict(identity=identity, parity=probe, evaluation=evidence)
            if path.suffix == ".babel":
                result["native"] = command(ENGINE, "check-q8", "fresh-" + task, path)
            records[f"{name}-{task}"] = (raw.tobytes(), result)
        print(f"Assessed {name} on both banks.", flush=True)
        return records

    with ZipFile(root / "assessment.zip", "x") as archive:
        def put(name, data):
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)

        put("exposure.json", json_bytes(access))
        put("controls.json", json_bytes(controls))
        for task, bank in banks.items():
            put(task + ".json", json_bytes(bank))
        with ThreadPoolExecutor(max_workers=2) as pool:
            for results in pool.map(evaluate, cohort):
                for name, (raw, evidence) in results.items():
                    put(name + ".bin", raw)
                    put(name + ".json", json_bytes(evidence))
    save(root / "assessment-run.json", dict(workers=2, seconds=(time.time_ns() - access["first_access_unix_ns"]) / 1e9))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Python assertions must be enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("freeze", help="Full Git commit ID of the frozen checkpoint cohort")
    args = parser.parse_args()
    configure_torch()
    assess(args.root, args.freeze)
