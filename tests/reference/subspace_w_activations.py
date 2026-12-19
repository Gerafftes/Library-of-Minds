"""Fit discovery-only PCA and diagnostic readouts, then intervene on native byte-head inputs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
from statistics import median
import subprocess

import numpy as np

from fitness_q import verified_archive
from recovery_t import q8
from train_frozen_core import ROOT, json_bytes, sha256, write_shared

EVIDENCE = ROOT / "docs/results/phase7-4"
PLAN = ROOT / "docs/phase-7.4-subspace-plan.md"
D = 64
DIMS = (1, 2, 4, 8, 16, 32, D)
SPLITS = ("discovery", "validation", "position")
Q_GROUPS = {
    "untrained": [f"random-architecture_aware-{s}" for s in (226, 7, 73)],
    "output_only": [f"old-character-trained-output-only-{s}" for s in (226, 73)],
    "frozen_core": [f"old-character-trained-frozen-core-{s}" for s in (226, 73)],
    "trained_full": [f"reference-character-full-{s}" for s in (226, 7, 73)],
    "evolution": [f"evo-character-frozen-{metric}" for metric in ("absolute", "relative", "combined")],
}


def load(path):
    return json.loads(path.read_bytes())


def write_csv(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def cohort(work):
    directory = work / "inputs"
    directory.mkdir(exist_ok=True)
    models = []

    def retain(group, name, data, identity, source):
        q8(data, identity)
        write_shared(directory / f"{name}.babel", data)
        models.append(dict(group=group, name=name, id=identity, source=source))

    prior = EVIDENCE / "fitness-q"
    with verified_archive(prior / "fitness-q-audit.zip", prior / "SHA256SUMS") as archive:
        catalog = {r["name"]: r["model_id"] for r in json.loads(archive.read("cohort.json"))["models"]}
        for group, names in Q_GROUPS.items():
            for name in names:
                member = f"models/{name}.babel"
                retain(group, name, archive.read(member), catalog[name], f"fitness-q-audit.zip:{member}")
    prior = EVIDENCE / "es-transformer"
    with verified_archive(prior / "es-transformer-audit.zip", prior / "SHA256SUMS") as archive:
        trials = [r for r in map(json.loads, archive.read("main-untrained.jsonl").splitlines())
                  if r["mode"] == "projected_q8"]
        for r in sorted(trials, key=lambda x: x["root"]):
            name = f'untrained-{r["root"]}-projected_q8'
            member = f"models/{name}.babel"
            retain("es", name, archive.read(member), r["incumbent_q8_id"], f"es-transformer-audit.zip:{member}")
    pairs = []
    for seed in (226, 73):
        variants = [f"old-character-trained-{g}-{seed}" for g in ("output-only", "frozen-core")]
        a, b = [q8((directory / f"{name}.babel").read_bytes(), catalog[name]) for name in variants]
        assert a[24576:-16640] == b[24576:-16640]
        pairs.append(dict(seed=seed, changed_embedding_codes=sum(x != y for x, y in zip(a[:24576], b[:24576])),
                          shared_trunk_sha256=sha256(a[24576:-16640])))
    assert len(models) == 16
    content = dict(plan_sha256=sha256(PLAN.read_bytes()), models=models, embedding_pairs=pairs)
    write_shared(work / "cohort.json", json_bytes(content))


def capture(engine, work):
    directory = work / "activations"
    directory.mkdir(exist_ok=True)
    write_shared(work / "banks.json", subprocess.check_output([engine, "banks"]))
    trials = load(work / "cohort.json")["models"]

    def run(trial):
        name = trial["name"]
        source = work / f"inputs/{name}.babel"
        report = subprocess.check_output([engine, "trace", source, directory / f"{name}.f32le"])
        assert json.loads(report)["model_id"] == trial["id"]
        write_shared(directory / f"{name}.json", report)

    with ThreadPoolExecutor(max_workers=3) as pool:
        for _ in pool.map(run, trials):
            pass


def axes(training, seed):
    _, singular, vt = np.linalg.svd(training, full_matrices=False)
    variances = singular**2 / (len(training) - 1)
    top = np.argmax(abs(vt), axis=1)
    signs = np.where(vt[np.arange(D), top] < 0, -1.0, 1.0)
    explained = variances / variances.sum() if variances.sum() else np.zeros(D)
    positive = explained[explained > 0]
    effective_rank = float(np.exp(-np.dot(positive, np.log(positive)))) if len(positive) else 0.0
    generator = np.random.default_rng(seed)
    return (
        {"pca": (vt * signs[:, None]).T,
         "random_ortho": np.linalg.qr(generator.standard_normal((D, D)))[0],
         "neurons": np.eye(D)[:, np.argsort(-np.var(training, axis=0), kind="stable")]},
        variances, explained, effective_rank,
    )


def linear_readout(projected, labels):
    x = projected["discovery"]
    y = np.eye(4)[labels["discovery"]]
    intercept = y.mean(axis=0)
    weights = np.linalg.solve(x.T @ x + 0.01 * len(x) * np.eye(x.shape[1]), x.T @ (y - intercept))
    return {f"{split}_exact": float(np.mean((projected[split] @ weights + intercept).argmax(axis=1) == labels[split]))
            for split in SPLITS}


def interventions(engine, model, labels, original, centered, offset, basis, variances, row):
    names = [("identity", 64)]
    state = [original]
    for n in DIMS[:-1]:
        for family in ("pca", "random_ortho", "neurons"):
            axis = basis[family][:, :n]
            component = (centered @ axis) @ axis.T
            names.append((f"keep_{family}", n))
            state.append(offset + component)
            if family != "random_ortho":
                names.append((f"remove_{family}", n))
                state.append(offset + centered - component)
    for family in ("pca", "neurons"):
        delta = np.sqrt(variances[0]) * basis[family][:, 0]
        for sign, label in ((1.0, "positive"), (-1.0, "negative")):
            names.append((f"shift_{family}_{label}", 1))
            state.append(original + sign * delta)
    data = np.asarray(state, dtype="<f4")
    pred = subprocess.check_output([engine, "readout", model], input=data.tobytes())
    answers = np.frombuffer(pred, dtype=np.uint8).reshape(len(names), len(labels))
    assert np.array_equal(answers[0], row["native_answers"])
    return [dict(model=row["model"], group=row["group"], method=kind, dimensions=n,
                 validation_raw_exact=float(np.mean(guess == labels)),
                 answer_change_fraction=float(np.mean(guess != answers[0])))
            for (kind, n), guess in zip(names, answers, strict=True)]


def analyze(engine, work, output):
    manifest = load(work / "cohort.json")
    assert manifest["plan_sha256"] == sha256(PLAN.read_bytes())
    banks = load(work / "banks.json")
    lengths = [len(banks[name]) for name in SPLITS]
    assert lengths == [96, 512, 128]
    assert all(len({r["prompt"] for r in banks[name]}) == len(banks[name]) for name in SPLITS)
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i+1:]:
            assert {r["prompt"] for r in banks[a]}.isdisjoint(r["prompt"] for r in banks[b])
    likes = {name: np.array([r["target"] - 65 for r in banks[name]]) for name in SPLITS}
    assert all(np.array_equal(np.bincount(v), [len(v) // 4] * 4) for v in likes.values())
    taps = banks["taps"]
    assert len(taps) == 6 and taps[-1] == "pre_head"
    offsets = np.cumsum([0, *lengths])
    readouts, spectrum, edits, raw_heads = [], [], [], []
    checked = 0
    for model_index, model in enumerate(manifest["models"]):
        name = model["name"]
        model_file = work / f"inputs/{name}.babel"
        q8(model_file.read_bytes(), model["id"])
        captured = load(work / f"activations/{name}.json")
        assert captured["model_id"] == model["id"] and captured["checked_logit_values"] >= sum(lengths) * 256
        checked += captured["checked_logit_values"]
        samples = np.fromfile(work / f"activations/{name}.f32le", dtype="<f4").astype(np.float64)
        samples = samples.reshape(sum(lengths), len(taps), D)
        assert np.isfinite(samples).all()
        native = np.array(captured["predictions"], dtype=np.int16)
        base = dict(model=name, group=model["group"])
        raw_heads.append(dict(**base, id=model["id"],
                              **{f"{split}_exact": float(np.mean(native[a:b] == likes[split] + 65))
                                 for split, a, b in zip(SPLITS, offsets[:-1], offsets[1:], strict=True)}))
        for i, tap in enumerate(taps):
            inputs = {split: samples[a:b, i] for split, a, b in zip(SPLITS, offsets[:-1], offsets[1:], strict=True)}
            offset = inputs["discovery"].mean(axis=0)
            centered = {split: inputs[split] - offset for split in SPLITS}
            discover = centered["discovery"]
            random_seed = 795_000 + model_index * len(taps) + i
            bases, variance, explained, rank = axes(discover, random_seed)
            scale = np.sqrt(np.mean(discover**2)) or 1.0
            classes = np.stack([discover[likes["discovery"] == k].mean(axis=0) for k in range(4)])
            pc_means = np.mean((classes @ bases["pca"])**2, axis=0)
            scatter = float(np.mean((discover @ bases["pca"])**2, axis=0).sum())
            for k, ratio in enumerate(explained, 1):
                spectrum.append(dict(**base, tap=tap, dimensions=k, eigenvalue=float(variance[k-1]),
                                     variance_fraction=float(ratio), cumulative_variance=float(explained[:k].sum()),
                                     effective_rank=rank, class_mean_variance_fraction=float(pc_means[:k].sum()/scatter) if scatter else 0.0))
            for family, axis in bases.items():
                projected = {split: (x @ axis) / scale for split, x in centered.items()}
                dims = (*range(1, 33), D) if family == "pca" else DIMS
                for n in dims:
                    readouts.append(dict(**base, label="trained_linear_diagnostic", tap=tap, basis=family,
                                         dimensions=n, projection_seed=random_seed,
                                         **linear_readout({s: projected[s][:, :n] for s in SPLITS}, likes)))
            if tap == "pre_head":
                edits.extend(interventions(engine, model_file, likes["validation"] + 65,
                                           inputs["validation"], centered["validation"], offset, bases, variance,
                                           dict(**base, native_answers=native[offsets[1]:offsets[2]])))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "activation-spectrum.csv", spectrum)
    write_csv(output / "activation-readouts.csv", readouts)
    write_csv(output / "activation-interventions.csv", edits)
    write_csv(output / "activation-native-head.csv", raw_heads)
    summary = {}
    for group in dict.fromkeys(r["group"] for r in raw_heads):
        heads = [r for r in raw_heads if r["group"] == group]
        rank = median(r["effective_rank"] for r in spectrum if r["group"] == group and r["tap"] == "pre_head" and r["dimensions"] == 1)
        profiles = {}
        for family in ("pca", "random_ortho", "neurons"):
            profiles[family] = {}
            for d in DIMS:
                matched = [r for r in readouts if r["group"] == group and r["tap"] == "pre_head"
                           and r["basis"] == family and r["dimensions"] == d]
                profiles[family][d] = {split: median(r[f"{split}_exact"] for r in matched) for split in SPLITS}
        summary[group] = dict(n=len(heads), rank=rank, profiles=profiles,
                              native_validation=median(r["validation_exact"] for r in heads),
                              native_position=median(r["position_exact"] for r in heads))
    write_shared(output / "activation-summary.json", json_bytes(dict(
        checked_logit_values=checked, cohorts=summary, embedding_pairs=manifest["embedding_pairs"],
    )))
    print(f"Checked {checked:,} original logit values and {len(edits)} native-head interventions.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "capture", "analyze"):
        entry = sub.add_parser(command)
        if command != "prepare":
            entry.add_argument("engine", type=Path)
        entry.add_argument("work", type=Path)
        if command == "analyze":
            entry.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        cohort(args.work)
    elif args.command == "capture":
        capture(args.engine, args.work)
    else:
        analyze(args.engine, args.work, args.output)
