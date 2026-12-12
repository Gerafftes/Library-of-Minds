"""Verify the frozen Rust ES traces with an independent, dense NumPy implementation."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

PLAN = Path(__file__).resolve().parents[2] / "docs/results/phase7-4/es-controls/plan.json"
NOISE_VERSION = "splitmix64-pcg64-standard-normal-fp32-v1"
VERSIONS = {
    "basic": "es-basic-v1",
    "antithetic": "es-antithetic-v1",
    "rank_based": "es-rank-based-v1",
    "layer_scaled": "es-layer-scaled-v1",
    "masked": "es-masked-v1",
}
MASK = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15


def mix(value):
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK
    return value ^ (value >> 31)


def same_bits(a, b):
    return np.array_equal(np.asarray(a, dtype=np.float32).view(np.uint32),
                          np.asarray(b, dtype=np.float32).view(np.uint32))


def layout(variant, dimension):
    version = variant["version"]
    if version == VERSIONS["masked"]:
        locations = np.concatenate([np.arange(r["start"], r["end"]) for r in variant["editable"]])
    else:
        locations = np.arange(dimension)
    if version == VERSIONS["layer_scaled"]:
        scales = np.repeat([v["scale"] for v in variant["layers"]], [v["count"] for v in variant["layers"]])
    else:
        scales = np.ones(locations.size)
    return locations, scales.astype(np.float32)


def step(config, center, iteration, objective):
    """Build the whole perturbation matrix on the reference side only."""
    variant = config["variant"]
    antithetic = variant["version"] == VERSIONS["antithetic"]
    n = config["population"]
    independent = n // 2 if antithetic else n
    enabled, scales = layout(variant, center.size)
    master = config["seed"]
    seeds = [mix((master + GAMMA * (1 + iteration * independent + slot)) & MASK)
             for slot in range(independent)]
    base = np.stack([np.random.Generator(np.random.PCG64(seed)).standard_normal(enabled.size)
                     for seed in seeds]).astype(np.float32) * scales
    if antithetic:
        directions = np.stack((base, -base), axis=1).reshape(n, enabled.size)
        ledger = [dict(seed=str(seed), negate=negative) for seed in seeds for negative in (False, True)]
    else:
        directions = base
        ledger = [dict(seed=str(seed), negate=False) for seed in seeds]
    candidates = np.tile(center, (n, 1))
    candidates[:, enabled] = center[enabled] + np.float32(config["sigma"]) * directions

    rewards = objective(candidates[:, enabled].astype(np.float64))
    mean = float(np.mean(rewards))
    std = float(np.std(rewards, ddof=0))
    updated = center.copy()
    skipped = bool(np.all(rewards == rewards[0]))
    if skipped:
        mean, std = float(rewards[0]), 0.0
    else:
        if variant["version"] == VERSIONS["rank_based"]:
            # Pair comparisons give mean ranks directly, including exact ties.
            smaller = (rewards[:, None] > rewards[None, :]).sum(axis=1)
            equal = (rewards[:, None] == rewards[None, :]).sum(axis=1)
            weights = (smaller + (equal - 1) / 2) / (n - 1) - 0.5
        else:
            weights = (rewards - mean) / std
        summed = weights @ directions.astype(np.float64)
        updated[enabled] = center[enabled].astype(np.float64) + (float(np.float32(config["learning_rate"])) / n) * summed
    return dict(ledger=ledger, candidates=candidates, rewards=rewards, center=updated,
                mean=mean, std=std, skipped=skipped)


def points(spec, split):
    layout = spec["feature_layout"]
    pairs = spec["pairs_per_split"]
    i = np.arange(pairs)
    tangent = (i - pairs / 2) * layout["tangent_step"] + layout["tangent_shift_" + split]
    margin = layout["margin_" + split + "_base"] + (i % layout["margin_cycle"]) * layout["margin_step"]
    label = np.tile([-1.0, 1.0], pairs)
    signal = label * np.repeat(margin, 2)
    t = np.repeat(tangent, 2)
    return np.stack((layout["center_x"] + signal + layout["tangent_x"] * t,
                     layout["center_y"] + layout["signed_y"] * signal + t,
                     np.ones(t.size)), axis=1), label


def evaluators(plan, problem):
    if problem == "quadratic":
        target = np.asarray(plan[problem]["target"], dtype=np.float32).astype(np.float64)

        def loss(v):
            return ((v - target)**2).mean(axis=-1)

        return lambda v: -loss(v), lambda v: dict(mse=float(loss(v)))

    spec = plan["linear"]
    train, labels = points(spec, "train")
    test, test_labels = points(spec, "test")
    assert labels.sum() == test_labels.sum() == 0
    assert set(map(tuple, train)).isdisjoint(map(tuple, test))

    def observe(v):
        prediction = test @ v
        return dict(test_accuracy=float(((prediction >= 0) == (test_labels > 0)).mean()),
                    test_loss=float(np.logaddexp(0.0, -prediction * test_labels).mean()))

    return lambda v: -np.logaddexp(0.0, -(v @ train.T) * labels).mean(axis=1), observe


def validate_setup(actual, name, spec, initial, plan, seed, fixture=False):
    expected_variant = {"version": VERSIONS[name]}
    if name == "layer_scaled":
        expected_variant["layers"] = spec["layer_scales"]
    if name == "masked":
        initial = [plan["masked_sentinels"][0], *initial, plan["masked_sentinels"][1]]
        expected_variant.update(dimension=len(initial), editable=[dict(start=1, end=len(initial)-1)])
    config = actual["config"]
    assert config["variant"] == expected_variant
    assert config["seed"] == seed and same_bits(actual["initial"], initial)
    settings = spec if fixture else plan
    assert config["population"] == settings["population"] and same_bits(config["sigma"], settings["sigma"])
    assert config["workers"] == (1 if fixture else plan["workers"])
    assert config["memory_budget_bytes"] == plan["memory_budget_bytes"]
    rate = spec["rank_learning_rate"] if name == "rank_based" and not fixture else spec["learning_rate"]
    assert same_bits(config["learning_rate"], rate)
    assert actual["memory_bytes"] <= config["memory_budget_bytes"]
    return config, np.asarray(initial, dtype=np.float32)


def check_delta(errors, label, actual, expected, tolerance):
    difference = float(np.max(np.abs(np.asarray(actual, dtype=np.float64) - np.asarray(expected, dtype=np.float64))))
    assert difference <= tolerance, (label, difference, tolerance)
    errors[label] = max(errors[label], difference)


def compare_iteration(plan, config, before, logged, expected, iteration, errors):
    assert logged["seeds"] == expected["ledger"], ("seed ledger", iteration)
    report = logged["report"]
    assert (report["iteration"], report["evaluations"]) == (iteration, config["population"])
    assert report["update"] == ("skipped_zero_spread" if expected["skipped"] else "applied")
    if expected["skipped"]:
        assert report["replayed_directions"] == 0 and same_bits(before, logged["center"])
    else:
        assert 1 <= report["replayed_directions"] <= config["population"]
    eps = plan["reward_atol"]
    check_delta(errors, "rewards", logged["rewards"], expected["rewards"], eps)
    check_delta(errors, "reward_mean", report["reward_mean"], expected["mean"], eps)
    check_delta(errors, "reward_std", report["reward_std"], expected["std"], eps)
    after = np.asarray(logged["center"], dtype=np.float32)
    check_delta(errors, "step_center", after, expected["center"], plan["coordinate_atol"])
    check_delta(errors, "realized_update_l2", report["realized_update_l2"],
                np.linalg.norm(after.astype(np.float64) - before.astype(np.float64)), eps)
    if config["variant"]["version"] == VERSIONS["masked"]:
        enabled, _ = layout(config["variant"], after.size)
        frozen = np.setdiff1d(np.arange(after.size), enabled)
        assert same_bits(before[frozen], after[frozen])


def verify_fixture(plan, fixture, errors):
    spec = plan["fixture"]
    name = fixture["variant"]
    config, before = validate_setup(fixture, name, spec, spec["center"], plan, spec["seed"], fixture=True)
    iteration = spec["completed_iterations"]
    assert fixture["initial_iteration"] == iteration
    if fixture["reward"] == "constant":
        def objective(v):
            return np.full(v.shape[0], spec["constant_reward"])
    else:
        assert fixture["reward"] == "bucketed"

        def objective(v):
            return np.floor(spec["bucket_scale"] * (v[:, 0] + v[:, 1] / 4 - v[:, 2] / 8))

    expected = step(config, before, iteration, objective)
    compare_iteration(plan, config, before, fixture, expected, iteration, errors)
    check_delta(errors, "candidate_coordinates", fixture["candidates"], expected["candidates"], plan["coordinate_atol"])
    if name == "rank_based" and fixture["reward"] == "bucketed":
        assert 1 < len(set(fixture["rewards"])) < config["population"]
    return same_bits(fixture["candidates"], expected["candidates"])


def verify_control(plan, control, errors):
    problem = control["problem"]
    spec = plan[problem]
    name = control["variant"]
    seed = control["config"]["seed"]
    config, before = validate_setup(control, name, spec, spec["initial"], plan, seed)
    active, _ = layout(config["variant"], before.size)
    objective, measure = evaluators(plan, problem)
    independent = before.copy()
    initial = measure(independent[active].astype(np.float64))
    assert len(control["trace"]) == plan["iterations"]
    for key, value in initial.items():
        check_delta(errors, "control_metric", control["initial_metrics"][key], value, plan["reward_atol"])
    identical = 0
    reached = None

    def passes(metrics):
        if problem == "quadratic":
            return (metrics["mse"] <= spec["final_mse_max"]
                    and metrics["mse"] <= spec["final_fraction_of_initial_max"] * initial["mse"])
        return metrics["test_accuracy"] >= spec["test_accuracy_min"] and metrics["test_loss"] <= spec["test_loss_max"]

    for i, observation in enumerate(control["trace"]):
        expected = step(config, before, i, objective)
        compare_iteration(plan, config, before, observation, expected, i, errors)
        independent = (expected if same_bits(before, independent)
                       else step(config, independent, i, objective))["center"]
        before = np.asarray(observation["center"], dtype=np.float32)
        check_delta(errors, "trajectory_center", before, independent, plan["coordinate_atol"])
        identical += same_bits(before, independent)
        metrics = measure(before[active].astype(np.float64))
        for key, value in metrics.items():
            check_delta(errors, "control_metric", observation["metrics"][key], value, plan["reward_atol"])
        if reached is None and passes(metrics):
            reached = i + 1
    measured = measure(before[active].astype(np.float64))
    assert control["passed"] and passes(measured) and passes(measure(independent[active].astype(np.float64)))
    for key, value in measured.items():
        check_delta(errors, "control_metric", control["final_metrics"][key], value, plan["reward_atol"])
    return dict(variant=name, problem=problem, seed=seed, iterations=plan["iterations"],
                evaluations=plan["iterations"] * plan["population"], first_passing_iteration=reached,
                bit_identical_steps=identical, workspace_bytes=control["memory_bytes"],
                **{"initial_" + k: v for k, v in initial.items()}, **{"final_" + k: v for k, v in measured.items()})


def write_artifacts(plan, trace_path, output):
    plan_bytes = PLAN.read_bytes()
    raw = trace_path.read_bytes()
    header, *rows = map(json.loads, raw.splitlines())
    assert header["plan"] == plan["version"] and header["plan_sha256"] == hashlib.sha256(plan_bytes).hexdigest()
    assert header["noise_version"] == NOISE_VERSION
    assert (header["parameter_dtype"], header["reduction_dtype"]) == ("f32", "f64")
    assert Counter(row["type"] for row in rows) == dict(fixture=10, control=30, workspace=1, babel_mask=3)
    fixture_keys = {(r["variant"], r["reward"]) for r in rows if r["type"] == "fixture"}
    assert fixture_keys == {(v, reward) for v in plan["variants"] for reward in ("bucketed", "constant")}
    control_keys = {(r["variant"], r["problem"], r["config"]["seed"]) for r in rows if r["type"] == "control"}
    assert control_keys == {(v, p, s) for v in plan["variants"] for p in ("quadratic", "linear") for s in plan["seeds"]}
    errors = Counter()
    results = []
    exact_fixtures = 0
    masks = []
    layout_map = {"full_model": [(0, 108288)], "frozen_core": [(0, 24576), (91648, 108288)],
                  "output_only": [(91648, 108288)]}
    for row in rows:
        kind = row["type"]
        if kind == "fixture":
            exact_fixtures += verify_fixture(plan, row, errors)
        elif kind == "control":
            results.append(verify_control(plan, row, errors))
        elif kind == "workspace":
            workspace = row
            assert row["dimension"] == 108288 and row["report"]["evaluations"] == 128
            assert row["config"]["memory_budget_bytes"] == 2 * 1024 * 1024
            assert row["config"]["workers"] == 1 and row["memory_bytes"] < row["config"]["memory_budget_bytes"]
            assert row["report"]["update"] == "applied" and row["report"]["realized_update_l2"] > 0
            assert f"above the {row['memory_bytes'] - 1}-byte workspace budget" in row["budget_underflow_rejection"]
        elif kind == "babel_mask":
            regions = layout_map[row["scope"]]
            assert row["config"]["variant"] == dict(
                version=VERSIONS["masked"], dimension=108288,
                editable=[dict(start=i, end=j) for i, j in regions],
            )
            assert row["editable_coordinates"] == sum(j - i for i, j in regions)
            assert row["frozen_changed"] == 0 and row["report"]["realized_update_l2"] > 0
            masks.append(row)
    assert {row["scope"] for row in masks} == set(layout_map)
    assert all(result["first_passing_iteration"] is not None for result in results)
    output.mkdir(parents=True, exist_ok=True)
    (output / "plan.json").write_bytes(plan_bytes)
    with (output / "by-seed.csv").open("w", newline="") as stream:
        fields = list(dict.fromkeys(key for result in results for key in result))
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    summary = dict(
        header=header, python_numpy_version=np.__version__, all_controls_passed=True,
        controls=len(results), control_steps=sum(r["iterations"] for r in results),
        bit_identical_control_steps=sum(r["bit_identical_steps"] for r in results),
        bit_identical_candidate_fixtures=exact_fixtures, fixture_steps=10,
        zero_spread_skips=5, control_evaluations=sum(r["evaluations"] for r in results),
        max_abs_reference_errors=dict(errors), workspace=workspace, babel_masks=masks,
    )
    (output / "verification.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    with ZipFile(output / "es-audit.zip", "w") as archive:
        for name, blob in (("plan.json", plan_bytes), ("controls.jsonl", raw)):
            member = ZipInfo(name)
            member.external_attr = 0o100644 << 16
            archive.writestr(member, blob, compress_type=ZIP_DEFLATED, compresslevel=6)
    with ZipFile(output / "es-audit.zip") as archive:
        assert archive.testzip() is None
    assets = ("by-seed.csv", "es-audit.zip", "plan.json", "verification.json")
    (output / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256((output / name).read_bytes()).hexdigest()}  {name}\n" for name in assets))
    print(f"Verified {len(results)} controls, {summary['control_steps']} ordered steps, "
          f"10 fixtures and 3 Babel masks. Max coordinate error {max(errors['step_center'], errors['trajectory_center']):.3g}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_artifacts(json.loads(PLAN.read_bytes()), args.trace, args.output)


if __name__ == "__main__":
    main()
