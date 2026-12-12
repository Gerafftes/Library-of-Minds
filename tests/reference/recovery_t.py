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
from generate_weight_reference import below, draws, structured_address
from model import create_model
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


def interval(values):
    values = list(values)
    q1, _, q3 = quantiles(values, n=4, method="inclusive")
    return dict(min=min(values), q1=q1, median=median(values), q3=q3, max=max(values))


def describe_damage(rows, threshold):
    families = {}
    for mechanism in ("independent", "chain"):
        group = [r for r in rows if r["recipe"]["mechanism"] == mechanism]
        stages = []
        for dose in DOSES:
            batch = [r for r in group if r["recipe"]["percent"] == dose]
            assert len(batch) == 8
            scores = [r["observation"]["raw_exact"] for r in batch]
            stages.append(dict(
                percent=dose, changed_codes=batch[0]["distance"]["hamming"], n=len(batch),
                accuracy=interval(scores), below_threshold=sum(a < threshold for a in scores),
                at_or_below_chance=sum(a <= 0.25 for a in scores),
                tensor_normalized_rms=interval(r["distance"]["tensor_normalized_rms"] for r in batch),
            ))
        crossing_threshold = []
        crossing_chance = []
        for rep in range(8):
            trajectory = [r for r in group if r["recipe"]["replicate"] == rep]
            crossing_threshold.append(next((r["recipe"]["percent"] for r in trajectory
                                            if r["observation"]["raw_exact"] < threshold), None))
            crossing_chance.append(next((r["recipe"]["percent"] for r in trajectory
                                         if r["observation"]["raw_exact"] <= 0.25), None))
        families[mechanism] = dict(
            stages=stages, first_below_threshold=crossing_threshold, first_at_or_below_chance=crossing_chance,
        )
    resets = {}
    for scope in TENSORS:
        batch = [r for r in rows if r["recipe"].get("scope") == scope]
        scores = [r["observation"]["raw_exact"] for r in batch]
        resets[scope] = dict(
            replaced_sites=batch[0]["recipe"]["count"], changed_codes=interval(r["distance"]["hamming"] for r in batch),
            accuracy=interval(scores), below_threshold=sum(a < threshold for a in scores),
            at_or_below_chance=sum(a <= 0.25 for a in scores), n=len(scores),
        )
    return dict(families=families, resets=resets)


def expected_rows(mask, seed, raw):
    stream = draws(seed)
    ranks = set()
    for end in range(len(mask) - 17, len(mask)):
        rank = below(stream, end + 1)
        ranks.add(end if rank in ranks else rank)
    changes = []
    for rank in sorted(ranks):
        i = mask[rank]
        byte = raw[i]
        before = byte if byte < 128 else byte - 256
        magnitude = 1 + below(stream, 8)
        step = magnitude if below(stream, 2) else -magnitude
        after = max(-128, min(127, before + step))
        if after == before:
            after = max(-128, min(127, before - step))
        changes.append(dict(index=i, before=before, after=after))
    return changes


def audit_recovery(work, starts, visit_incumbent=None):
    header, *runs = jsonl(work / "recovery.jsonl")
    assert header["type"] == "header" and header["starts_sha256"] == sha256((work / "starts.json").read_bytes())
    assert (header["version"], header["provenance"], header["reference_id"]) == (
        VERSION, "trained_reference_recovery", REFERENCE)
    assert (header["discovery_rows"], header["validation_rows"], header["validation_seed"]) == (96, 512, 74626)
    assert header["trunk_evaluations"] == 608
    assert header["checkpoints"] == list(CHECKPOINTS) and header["methods"] == list(METHODS)
    expected = {(s["name"], m) for s in starts["starts"] for m in METHODS}
    assert {(r["start"], r["method"]) for r in runs} == expected and len(runs) == len(expected) == 32
    names = {s["name"]: s for s in starts["starts"]}
    mask = starts["mask_indices"]
    editable = set(mask)
    parameters = [(name, tuple(param.shape)) for name, param in create_model(0).named_parameters()]
    samples = {}
    warmstarts = {}
    for run in runs:
        start = names[run["start"]]
        method = run["method"]
        assert run["type"] == "run" and run["provenance"] == "trained_reference_recovery"
        assert (start["model_id"], start["severity"], start["search_seed"]) == (
            run["start_id"], run["severity"], run["search_seed"])
        data = (work / start["address_file"]).read_bytes()
        assert sha256(data) == start["address_sha256"]
        damaged = q8(data, start["model_id"])
        trace = run["trace"]
        assert len(trace) == 250 and run["optimization_logits"] == 24000
        assert run["validation_logits"] == len(CHECKPOINTS) * 512
        assert warmstarts.setdefault(run["start"], trace[:8]) == trace[:8]
        assert [p["candidates"] for p in run["curve"]] == list(CHECKPOINTS)
        by_id = {}
        scores = {}
        population = []
        cells = {}
        best = start["model_id"]
        for sequence, item in enumerate(trace):
            identity, origin, cell = item["model_id"], item["origin"], item["cell"]
            assert item["ordinal"] == sequence + 1 and 0 <= cell < 100 and 0 <= item["combined"] <= 1
            seed = (start["search_seed"] + sequence * 0x9E3779B9) % 2**32
            if sequence == 0:
                assert origin["kind"] == "damaged" and identity == run["start_id"]
                raw = damaged
            elif sequence < 8 or method == "random_search":
                assert origin == dict(kind="sample", seed=seed)
                if seed not in samples:
                    donor = structured_address("architecture_aware", seed, parameters)
                    samples[seed] = bytes(donor[i] for i in mask)
                projected = bytearray(damaged)
                for i, byte in zip(mask, samples[seed], strict=True):
                    projected[i] = byte
                raw = bytes(projected)
            else:
                assert origin["kind"] == "mutation" and origin["seed"] == seed
                if method == "hill_climbing":
                    parent = best
                else:
                    pool = (population if method == "standard_evolution"
                            else [cells[cell] for cell in sorted(cells)])
                    key = ((start["search_seed"] << 32) | sequence) ^ 0x4D41502D5041524E
                    stream = draws((key - 0x9E3779B97F4A7C15) % 2**64)
                    parent = pool[below(stream, len(pool))]
                assert origin["parent_id"] == parent
                mutated = bytearray(by_id[parent])
                assert origin["changes"] == expected_rows(mask, seed, mutated)
                for change in origin["changes"]:
                    assert change["index"] in editable
                    mutated[change["index"]] = change["after"] % 256
                raw = bytes(mutated)
            assert sha256(MAGIC + raw) == identity
            by_id[identity] = raw
            scores[identity] = (-item["combined"], identity)
            best = min((best, identity), key=scores.__getitem__)
            cells[cell] = min((cells.get(cell, identity), identity), key=scores.__getitem__)
            if method == "standard_evolution":
                population = sorted(set(population + [identity]), key=scores.__getitem__)[:8]
            assert item["incumbent_id"] == best and item["occupied_cells"] == len(cells)
            if visit_incumbent is not None:
                visit_incumbent(run, item["ordinal"], best, by_id[best])
        for point in run["curve"]:
            recorded = trace[point["candidates"] - 1]
            assert point["model_id"] == recorded["incumbent_id"]
            assert point["discovery_combined"] == -scores[point["model_id"]][0]
            assert point["optimization_logits"] == point["candidates"] * 96
            verify_observation(point["validation"], 512)
        assert run["endpoint_id"] == best
        endpoint = work / "endpoints" / run["endpoint_file"]
        assert q8(endpoint.read_bytes(), best) == by_id[best]
    return header, runs


def describe_recovery(runs, reference_exact, threshold):
    by_seed = []
    curves = {}
    for severity in SEVERITIES:
        curves[severity] = {}
        for method in METHODS:
            group = [r for r in runs if (r["severity"], r["method"]) == (severity, method)]
            assert len(group) == 4
            for run in group:
                start = run["curve"][0]["validation"]["raw_exact"]
                assert start < reference_exact
                for p in run["curve"]:
                    exact = p["validation"]["raw_exact"]
                    by_seed.append(dict(
                        severity=severity, method=method, start=run["start"], start_id=run["start_id"],
                        search_seed=run["search_seed"], model_id=p["model_id"], candidates=p["candidates"],
                        optimization_logits=p["optimization_logits"], damaged_raw_exact=start,
                        validation_raw_exact=exact, delta_raw_exact=exact-start,
                        recovered_fraction=(exact-start)/(reference_exact-start), recovered=exact >= threshold,
                        discovery_combined=p["discovery_combined"],
                        occupied_cells=run["trace"][p["candidates"]-1]["occupied_cells"],
                    ))
            curves[severity][method] = []
            for budget in CHECKPOINTS:
                points = [p for p in by_seed if (p["severity"], p["method"], p["candidates"]) == (severity, method, budget)]
                curves[severity][method].append(dict(
                    candidates=budget, optimization_logits=96*budget, n=len(points),
                    accuracy=interval(p["validation_raw_exact"] for p in points),
                    recovered_fraction=interval(p["recovered_fraction"] for p in points),
                    accuracy_gain=interval(p["delta_raw_exact"] for p in points),
                    full_recoveries=sum(p["recovered"] for p in points),
                ))
    return curves, by_seed


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def archive(work, output):
    files = [work / f for f in ("reference.babel", "reference.json", "starts.json", "damage.jsonl", "recovery.jsonl")]
    for directory in ("starts", "endpoints"):
        files.extend((work / directory).glob("*.babel"))
    assert len(files) == 5 + 8 + 32
    name = output / "recovery-audit.zip"
    with ZipFile(name, "w") as bundle:
        for path in sorted(files):
            member = ZipInfo(path.relative_to(work).as_posix())
            member.external_attr = 0o100644 << 16
            bundle.writestr(member, path.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=6)
    with ZipFile(name) as bundle:
        assert bundle.testzip() is None
        assert set(bundle.namelist()) == {p.relative_to(work).as_posix() for p in files}
    assets = sorted(p for p in output.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    (output / "SHA256SUMS").write_text("".join(f"{sha256(p.read_bytes())}  {p.name}\n" for p in assets))


def analyze(work, output):
    source = load(work / "reference.json")
    starts = load(work / "starts.json")
    assert source["plan_sha256"] == starts["plan_sha256"] == sha256(PLAN.read_bytes())
    assert starts["damage_sha256"] == sha256((work / "damage.jsonl").read_bytes())
    header, damage = damage_rows(work)
    assert header["recovery_mask"] == starts["mask_indices"]
    q8((work / "reference.babel").read_bytes(), REFERENCE)
    recovery_header, runs = audit_recovery(work, starts)
    threshold = header["retention_threshold"]
    accuracy = header["recovery_baseline"]["raw_exact"]
    curves, by_seed = describe_recovery(runs, accuracy, threshold)
    summary = dict(
        version=VERSION, reference=source, retention_threshold=threshold, recovery_reference_exact=accuracy,
        damage=describe_damage(damage, threshold), curves=curves, recovery_header=recovery_header,
        n_trials=len(runs), optimization_logits=sum(r["optimization_logits"] for r in runs),
        validation_logits=sum(r["validation_logits"] for r in runs),
    )
    output.mkdir(parents=True, exist_ok=True)
    write_shared(output / "summary.json", json_bytes(summary))
    write_shared(output / "starts.json", (work / "starts.json").read_bytes())
    write_csv(output / "recovery-by-seed.csv", by_seed)
    write_csv(output / "damage-by-seed.csv", [
        row["recipe"] | row["distance"] | dict(
            model_id=row["model_id"], functional_distance=row["functional_distance"],
            raw_exact=row["observation"]["raw_exact"], combined=row["observation"]["combined"],
        ) for row in damage
    ])
    from recovery_t_plots import plot
    plot(output, summary)
    archive(work, output)
    print(f"Verified {len(damage)} damage rows, {len(runs)} recovery trials and 8,000 proposal identities.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "select"):
        sub = subs.add_parser(name)
        sub.add_argument("work", type=Path)
    report = subs.add_parser("analyze")
    report.add_argument("work", type=Path)
    report.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "analyze":
        analyze(args.work, args.output)
    else:
        {"prepare": prepare, "select": select}[args.command](args.work)


if __name__ == "__main__":
    main()
