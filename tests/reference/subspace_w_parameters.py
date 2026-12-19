"""Verify Experiment W budgets and reconstruct each canonical address from its affine coordinates."""

import argparse
import hashlib
import itertools
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, median
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from generate_babel_reference import ADDRESS_BYTES, MAGIC, scale_for
from generate_weight_reference import structured_address
from model import create_model
from recovery_t import q8
from subspace_w_activations import load, write_csv
from train_frozen_core import json_bytes, sha256, write_shared

SEEDS = (226, 7, 73, 733, 7333, 73333)
DIMS = (16, 64, 256, 1024)
P = ADDRESS_BYTES
ARM = (("full", P), *((name, d) for name in ("random", "discovery") for d in DIMS))
SCOUT, POP, ROUNDS, BUDGET, BANK = 34, 32, 6, 232, 96


def partition(seed):
    pairs = []
    prefix = b"phase-7.4-W-basis-v1" + seed.to_bytes(8, "little")
    for i in range(P):
        digest = hashlib.sha256(prefix + i.to_bytes(4, "little")).digest()
        pairs.append((int.from_bytes(digest[:8], "little"), i, digest[8] % 2))
    pairs.sort()
    indices = np.array([i for _, i, _ in pairs])
    rank = np.empty(P, dtype=np.int32)
    rank[indices] = np.arange(P)
    signs = np.empty(P, dtype=np.float64)
    signs[indices] = [1.0 if s == 0 else -1.0 for _, _, s in pairs]
    return rank, signs


def verify_basis(d, kind, rank, signs, fitted, receipt):
    columns = rank % d
    values = fitted.astype(np.float64) if kind == "discovery" else signs
    norms = np.bincount(columns, weights=values**2, minlength=d)
    fallback = norms == 0
    assert int(np.count_nonzero(fallback)) == receipt["basis_fallback_columns"]
    values = np.where(fallback[columns], signs, values)
    norms = np.where(fallback, np.bincount(columns, minlength=d), norms)
    basis = (values * (1.0 / np.sqrt(norms))[columns]).astype("<f4")
    checks = np.bincount(columns, weights=basis.astype(np.float64)**2, minlength=d)
    assert np.max(abs(checks - 1.0)) < 1e-6
    encoded = np.empty(P, dtype=[("column", "<u2"), ("value", "<f4")])
    encoded["column"], encoded["value"] = columns, basis
    assert sha256(encoded.tobytes()) == receipt["basis_digest"]
    return columns, basis


def verify_address(path, receipt, raw, scales, fitted, permutation):
    kind, d = (receipt[k] for k in ("kind", "dimension"))
    trial = receipt["best"]
    address = q8(path.with_suffix(".babel").read_bytes(), trial["id"])
    z = np.fromfile(path.with_suffix(".f32le"), dtype="<f4")
    assert z.size == d and np.isfinite(z).all()
    initial = np.frombuffer(raw, dtype=np.int8)
    theta = initial.astype(np.float32) * scales
    if kind == "full":
        assert receipt["basis_digest"] == "identity"
        theta += z
    else:
        columns, basis = verify_basis(d, kind, *permutation, fitted, receipt)
        theta += basis * z[columns]
    result = np.rint(theta / scales).clip(-128, 127).astype(np.int8)
    assert result.tobytes() == address, path.name
    assert int(np.count_nonzero(result != initial)) == trial["changed_q8"]
    achieved = (result.astype(np.float64) - initial) * scales
    assert isclose(sqrt(np.mean(achieved**2)), trial["rms_q8"], abs_tol=1e-14)
    return int(np.count_nonzero(z)), sqrt(np.mean(z.astype(np.float64)**2))


def audit_trial(data, scout, seed, kind, d, discovery_bytes):
    assert (data["initialization"], data["kind"], data["dimension"]) == (seed, kind, d)
    assert data["discovery_evaluations"] == BUDGET and data["logical_logits"] == BUDGET * BANK
    assert data["shared_scout_evaluations"] == SCOUT and data["arm_transformer_calls"] == ROUNDS * (POP + 1) * BANK
    assert data["logical_prompt_bytes"] == BUDGET * discovery_bytes
    assert data["basis_seed"] == 792_000 + seed
    assert data["recipe"]["seed"] == 791_000 + seed and data["recipe"]["population"] == POP
    assert data["recipe"]["workers"] == 1 and data["workspace_bytes"] <= data["recipe"]["memory_budget_bytes"]
    assert isclose(data["recipe"]["sigma"], 0.015625 * sqrt(P/d), rel_tol=1e-7)
    assert isclose(data["recipe"]["learning_rate"], 0.25 * sqrt(P/d), rel_tol=1e-7)
    trace = data["trace"]
    assert data["root"] == scout[0] and len(trace) == ROUNDS * (POP + 1)
    assert all(0 <= t["combined"] <= 1 and 0 <= t["raw_exact"] <= 1 for t in trace)
    assert len({t["id"] for t in scout + trace}) == data["unique_paid_addresses"]

    def rank(t):
        return -t["combined"], t["id"]

    best = scout[0]
    assert len(data["rounds"]) == ROUNDS
    for i, round_ in enumerate(data["rounds"]):
        batch = trace[i * (POP + 1):(i + 1) * (POP + 1)]
        best = min((best, *batch), key=rank)
        assert round_["iteration"] == i + 1 and round_["evaluations"] == SCOUT + (i + 1) * (POP + 1)
        assert round_["center_id"] == batch[-1]["id"] and round_["report"]["evaluations"] == POP
        assert round_["best_id"] == best["id"] and round_["best_combined"] == best["combined"]
        assert round_["best_raw_exact"] == best["raw_exact"]
    assert best == data["best"]


def describe(rows):
    group = {}
    full = {row["seed"]: row for row in rows if row["kind"] == "full"}
    indices = np.array(list(itertools.product(range(len(SEEDS)), repeat=len(SEEDS))))
    for kind, dims in ARM:
        matched = sorted([r for r in rows if r["kind"] == kind and r["dimensions"] == dims], key=lambda r: r["seed"])
        assert len(matched) == len(SEEDS)
        entry = dict(above_chance=sum(r["raw_exact"] > 0.25 for r in matched),
                     mean_q8_changes_per_proposal=mean(r["mean_q8_changes_per_proposal"] for r in matched),
                     median_arm_elapsed_seconds=median(r["arm_elapsed_seconds"] for r in matched))
        for key in ("raw_exact", "combined"):
            scores = [r[key] for r in matched]
            deltas = np.array([r[key] - full[r["seed"]][key] for r in matched])
            bootstrap = deltas[indices].mean(axis=1)
            ci = np.quantile(bootstrap, [0.025, 0.975])
            entry[key] = dict(min=min(scores), median=median(scores), mean=mean(scores), max=max(scores),
                              paired_gain_mean=float(deltas.mean()), wins=int(np.sum(deltas > 0)),
                              ties=int(np.sum(deltas == 0)), losses=int(np.sum(deltas < 0)),
                              paired_bootstrap_95=ci.tolist())
        raw = entry["raw_exact"]
        entry["practical_gain"] = raw["paired_gain_mean"] >= 0.05 and raw["paired_bootstrap_95"][0] > 0
        group.setdefault(kind, {})[dims] = entry
    return group


def pack(work, output):
    files = [work / name for name in ("banks.json", "cohort.json", "provenance.json")]
    if (work / "replay.json").exists():
        files.append(work / "replay.json")
    files.extend(sorted(work.glob("scout-*")))
    for name in ("activations", "inputs", "search"):
        files.extend(sorted((work / name).iterdir()))
    with ZipFile(output / "subspace-w-audit.zip", "w") as archive:
        for path in files:
            member = str(path.relative_to(work))
            archive.writestr(ZipInfo(member), path.read_bytes(), compress_type=ZIP_DEFLATED)


def replay_digest(path):
    if path.suffix == ".json":
        row = load(path)
        return sha256(json_bytes({k: v for k, v in row.items() if k not in ("seconds", "basis_seconds")}))
    return sha256(path.read_bytes())


def verify_replay(work, replay):
    # Repeat all nine arms for the first seed, including validation and the shared draft.
    seed = SEEDS[0]
    paths = [f"scout-{seed}.{suffix}" for suffix in ("json", "f32le")]
    paths += [f"search/{seed}-{kind}-{d}.{suffix}" for kind, d in ARM
              for suffix in ("json", "f32le", "babel", "validation.json")]
    digest = {name: replay_digest(work / name) for name in paths}
    assert digest == {name: replay_digest(replay / name) for name in paths}
    write_shared(work / "replay.json", json_bytes(dict(seed=seed, checksums_without_wall_time=digest)))
    print(f"Replayed all nine arms for seed {seed}, including the Q8 exports.", flush=True)


def main(work, output, archive):
    parameters = [(name, tuple(param.shape)) for name, param in create_model(0).named_parameters()]
    scales = np.concatenate([np.full(int(np.prod(shape)), scale_for(name), dtype=np.float32)
                             for name, shape in parameters])
    banks = load(work / "banks.json")
    discovery_bytes = sum(len(r["prompt"].encode()) for r in banks["discovery"])
    assert len(banks["discovery"]) == BANK and len(scales) == P
    if (work / "replay.json").exists():
        receipt = load(work / "replay.json")
        for name, digest in receipt["checksums_without_wall_time"].items():
            assert replay_digest(work / name) == digest
    rows, curves = [], []
    for seed in SEEDS:
        scouts = load(work / f"scout-{seed}.json")
        scout = scouts["trace"]
        raw = structured_address("architecture_aware", seed, parameters)
        assert scout[0]["id"] == sha256(MAGIC + raw)
        assert len(scout) == SCOUT and scouts["logits"] == SCOUT * BANK
        assert scouts["initialization"] == seed and scouts["recipe"]["seed"] == 790_000 + seed
        fitted = np.fromfile(work / f"scout-{seed}.f32le", dtype="<f4")
        assert fitted.size == P and np.isfinite(fitted).all()
        assert isclose(np.linalg.norm(fitted.astype(np.float64)), scouts["report"]["realized_update_l2"], abs_tol=1e-10)
        permutation = partition(792_000 + seed)
        for kind, d in ARM:
            path = work / f"search/{seed}-{kind}-{d}"
            data = load(path.with_suffix(".json"))
            audit_trial(data, scout, seed, kind, d, discovery_bytes)
            count, rms = verify_address(path, data, raw, scales, fitted, permutation)
            validated = load(path.with_suffix(".validation.json"))
            assert validated["id"] == data["best"]["id"]
            assert validated["seed"] == 74950 and validated["logits"] == 512
            assert validated["raw_exact"] * 512 == round(validated["raw_exact"] * 512)
            proposals = [r for i, r in enumerate(data["trace"], 1) if i % (POP + 1) != 0]
            rows.append(dict(seed=seed, kind=kind, dimensions=d, model_id=validated["id"],
                             evaluations=BUDGET, logical_logits=data["logical_logits"],
                             logical_prompt_bytes=data["logical_prompt_bytes"], arm_transformer_calls=data["arm_transformer_calls"],
                             validation_logits=validated["logits"], raw_exact=validated["raw_exact"], combined=validated["combined"],
                             start_discovery_combined=data["root"]["combined"], final_discovery_combined=data["best"]["combined"],
                             unique_paid_addresses=data["unique_paid_addresses"], changed_codes=data["best"]["changed_q8"],
                             nonzero_coefficients=count, coefficient_rms=rms,
                             mean_q8_changes_per_proposal=mean(r["changed_q8"] for r in proposals),
                             mean_q8_noise_rms=mean(r["rms_q8"] for r in proposals),
                             mean_clipped_per_proposal=mean(r["clipping"] for r in proposals),
                             basis_seconds=data["basis_seconds"], arm_elapsed_seconds=data["seconds"],
                             workspace_bytes=data["workspace_bytes"]))
            for point in data["rounds"]:
                curves.append(dict(seed=seed, kind=kind, dimensions=d, evaluations=point["evaluations"],
                                   logits=point["evaluations"] * BANK, model_id=point["best_id"],
                                   discovery_raw_exact=point["best_raw_exact"], discovery_combined=point["best_combined"]))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "parameter-by-seed.csv", rows)
    write_csv(output / "parameter-discovery-curves.csv", curves)
    logical = sum(r["logical_logits"] for r in rows)
    physical = sum(r["arm_transformer_calls"] for r in rows) + len(SEEDS) * BANK * SCOUT
    digest = dict(runs=len(rows), public_validation_logits=sum(r["validation_logits"] for r in rows),
                  discovery_logical_logits=logical, discovery_physical_transformer_calls=physical,
                  max_optimizer_workspace_bytes=max(r["workspace_bytes"] for r in rows), arms=describe(rows))
    write_shared(output / "parameter-summary.json", json_bytes(digest))
    if archive:
        pack(work, output)
    print(f"Reconstructed {len(rows)} canonical Q8 exports at {BUDGET} paid evaluations each.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--replay", type=Path)
    options = parser.parse_args()
    if options.replay is not None:
        verify_replay(options.work, options.replay)
    main(options.work, options.output, options.pack)
