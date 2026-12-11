"""Prepare and analyze Phase 7.4 recovery from a known Q8 reference."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median, quantiles
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from fitness_q import verified_archive
from generate_babel_reference import ADDRESS_BYTES, MAGIC
from train_frozen_core import ROOT, json_bytes, sha256, write_shared

VERSION = "phase-7.4-recovery-t-v1"
REFERENCE = "cc18006de9f235626fb0d398284fb68d57bbe18cec005b3d598e631c4aa3e0d6"
PLAN = ROOT / "docs/phase-7.4-recovery-plan.md"
METHODS = ("random_search", "hill_climbing", "standard_evolution", "map_elites")
SEVERITIES = ("moderate", "severe")
DOSES = (0.001, 0.01, 0.1, 1, 5, 10, 25, 50, 100)
CHECKPOINTS = (1, 8, 10, 26, 52, 104, 160, 250)
TENSORS = ("token_embedding", "position_embedding", "attention", "feedforward",
           "layer_norm", "biases", "output_head", "full_model")


def load(path):
    return json.loads(path.read_bytes())


def jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def q8(data, identity):
    assert data.startswith(MAGIC) and len(data) == len(MAGIC) + ADDRESS_BYTES + 32, identity
    assert sha256(data[:-32]) == data[-32:].hex() == identity, identity
    return data[len(MAGIC):-32]


def prepare(work):
    q = ROOT / "docs/results/phase7-4/fitness-q"
    archive_path = q / "fitness-q-audit.zip"
    member = "models/reference-character-full-226.babel"
    with verified_archive(archive_path, q / "SHA256SUMS") as archive:
        reference = archive.read(member)
        q8(reference, REFERENCE)
        source = [r for r in map(json.loads, archive.read("scores.jsonl").splitlines())
                  if r.get("model_id") == REFERENCE and r.get("bank") == "validation"
                  and r.get("task") == "character" and "mutation_seed" not in r]
        assert len(source) == 1 and source[0]["scores"]["raw_exact"] == 1.0
    write_shared(work / "reference.babel", reference)
    write_shared(work / "reference.json", json_bytes(dict(
        version=VERSION, reference_id=REFERENCE,
        source=f"{archive_path.name}:{member}", reference_sha256=sha256(reference),
        plan_sha256=sha256(PLAN.read_bytes()),
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    )))


def verify_observation(row, n):
    assert len(row["outputs"]) == n
    assert row["raw_exact"] == sum(byte == 65 + i % 4 for i, byte in enumerate(row["outputs"])) / n
    assert 0 <= row["combined"] <= 1


def damage_rows(work):
    header, *rows = jsonl(work / "damage.jsonl")
    assert (header["version"], header["model_id"]) == (VERSION, REFERENCE)
    verify_observation(header["full_public_validation"], 4096)
    verify_observation(header["damage_baseline"], 256)
    verify_observation(header["recovery_baseline"], 512)
    assert header["full_public_validation"]["raw_exact"] == 1
    assert header["recovery_baseline"]["raw_exact"] >= header["retention_threshold"] == 0.95
    mask = header["recovery_mask"]
    assert len(mask) == len(set(mask)) == 260 and sorted(mask) == mask
    prior = header["damage_baseline"]["outputs"]
    counts = Counter()
    signed = {}
    resets = set()
    for row in rows:
        recipe = row["recipe"]
        mechanism = recipe["mechanism"]
        counts[mechanism] += 1
        verify_observation(row["observation"], 256)
        assert row["functional_distance"] == sum(
            a != b for a, b in zip(prior, row["observation"]["outputs"], strict=True)) / 256
        d = row["distance"]
        assert 0 <= d["hamming"] <= recipe["count"]
        assert d["hamming"] <= d["absolute_q8"] <= 255 * d["hamming"]
        if mechanism in ("independent", "chain"):
            stage, rep = recipe["stage"], recipe["replicate"]
            assert 0 <= stage < len(DOSES) and 0 <= rep < 8
            assert (recipe["percent"], recipe["strength"]) == (DOSES[stage], 32)
            assert recipe["count"] == d["hamming"] == max(1, int(DOSES[stage] * ADDRESS_BYTES / 100 + 0.5))
            key = (mechanism, rep, stage)
            assert key not in signed
            if mechanism == "chain":
                previous = signed.get((mechanism, rep, stage - 1))
                assert recipe["seed"] == 761000 + rep
                assert recipe["previous_model_id"] == (previous["model_id"] if previous else REFERENCE)
                assert recipe["additional_count"] == recipe["count"] - (previous["recipe"]["count"] if previous else 0)
            else:
                assert recipe["seed"] == 760000 + 100 * rep + stage
            signed[key] = row
        if mechanism == "reset":
            scope, rep = recipe["scope"], recipe["replicate"]
            assert scope in TENSORS and 0 <= rep < 8 and (scope, rep) not in resets
            assert recipe["seed"] == 762000 + 100 * TENSORS.index(scope) + rep
            assert recipe["percent"] == 100 and recipe["donor"] == "layer_specific"
            resets.add((scope, rep))
    assert counts["independent"] == counts["chain"] == 72 and counts["reset"] == 64
    return header, rows


def select(work):
    source = load(work / "reference.json")
    assert source["plan_sha256"] == sha256(PLAN.read_bytes())
    header, rows = damage_rows(work)
    reference = q8((work / "reference.babel").read_bytes(), REFERENCE)
    editable = set(header["recovery_mask"])
    starts = []
    directory = work / "starts"
    directory.mkdir(exist_ok=True)
    for severity in SEVERITIES:
        candidates = sorted((r for r in rows if r["recipe"]["mechanism"] == "start_candidate"
                             and r["recipe"]["severity"] == severity), key=lambda r: r["recipe"]["slot"])
        assert 16 <= len(candidates) <= 64
        chosen = []
        for slot, row in enumerate(candidates):
            recipe = row["recipe"]
            assert recipe["slot"] == slot and recipe["seed"] == (763000 if severity == "moderate" else 764000) + slot
            exact = row["observation"]["raw_exact"]
            if (0.50 <= exact <= 0.90 if severity == "moderate" else exact <= 0.375):
                chosen.append(row)
        assert len(chosen) >= 4, f"{severity} bracket underfilled"
        for row in chosen[:4]:
            recipe = row["recipe"]
            name, identity = recipe["name"], row["model_id"]
            assert name == f"{severity}-{recipe['slot']:02}"
            data = (work / "candidates" / f"{name}.babel").read_bytes()
            raw = q8(data, identity)
            changed = {i for i, (a, b) in enumerate(zip(reference, raw, strict=True)) if a != b}
            assert 0 < len(changed) == row["distance"]["hamming"] and changed <= editable
            write_shared(directory / f"{name}.babel", data)
            starts.append(dict(
                name=name, model_id=identity, severity=severity, search_seed=765000 + len(starts),
                address_file=f"starts/{name}.babel", address_sha256=sha256(data),
                damage=recipe, distances=row["distance"], enrollment_raw_exact=row["observation"]["raw_exact"],
            ))
    assert len({start["model_id"] for start in starts}) == 8
    write_shared(work / "starts.json", json_bytes(dict(
        version=VERSION, provenance="trained_reference_recovery", reference_id=REFERENCE,
        reference_sha256=source["reference_sha256"], plan_sha256=source["plan_sha256"],
        damage_sha256=sha256((work / "damage.jsonl").read_bytes()), mask_indices=header["recovery_mask"],
        starts=starts,
    )))
    print("Frozen starts:", [(s["name"], s["enrollment_raw_exact"]) for s in starts], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "select"):
        sub = subs.add_parser(name)
        sub.add_argument("work", type=Path)
    args = parser.parse_args()
    {"prepare": prepare, "select": select}[args.command](args.work)


if __name__ == "__main__":
    main()
