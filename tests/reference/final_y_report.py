"""Reproduce the public paired contrasts and the preregistered all-bank decisions."""

import argparse
from collections import Counter
from functools import cache
import itertools
import json
from math import comb
from pathlib import Path
from statistics import mean, median, stdev
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from final_y_audit import ARMS, CUTS, EVIDENCE, SCOPES, SEEDS, TASKS, WORK, audit_heldout, audit_runs, load, write_rows
from fitness_q import verified_archive
from train_frozen_core import json_bytes, sha256, write_shared


@cache
def resamples(n):
    if n <= 6:
        return np.array(list(itertools.product(range(n), repeat=n)))
    return np.random.default_rng(74698).integers(n, size=(50000, n))


def intervals(values):
    replicas = np.array(values)[resamples(len(values))]
    return np.quantile(replicas.mean(axis=1), [0.025, 0.975]).tolist()


def stats(values, bootstrap=False):
    if not values:
        return None
    result = dict(n=len(values), minimum=min(values), maximum=max(values), median=median(values),
                  mean=mean(values), standard_deviation=stdev(values) if len(values) > 1 else 0.0)
    if bootstrap:
        result["mean_bootstrap_95"] = intervals(values)
    return result


def paired(before, after, key):
    return [after[s][key] - before[s][key] for s in SEEDS]


QUALITY = (
    ("fp32_vs_standard", "fp32", "standard", "full_model", "full_model", "primary", 0.10),
    ("latent_vs_standard", "latent_q8", "standard", "full_model", "full_model", "primary", 0.10),
    ("projected_vs_standard", "projected_q8", "standard", "full_model", "full_model", "primary", 0.10),
    ("multi_vs_standard", "multi", "standard", "full_model", "full_model", "primary", 0.10),
    ("map_vs_random", "map", "random", "full_model", "full_model", "occupied", 5),
    ("improved_map_vs_random", "map_i50", "random", "full_model", "full_model", "occupied", 5),
    ("frozen_vs_full", "standard", "standard", "frozen_core", "full_model", "primary", 0.10),
)


def method_decision(gains, margin, rules):
    n = len(gains)
    wins = sum(d > margin for d in gains)
    p = sum(comb(n, k) for k in range(wins, n + 1)) / 2**n
    return dict(n=n, strict_win_margin=margin, wins=wins, illustrative_sign_p=p,
                required_pairs=rules["paired_trials_per_method_test"], required_wins=rules["minimum_method_wins"],
                confirmatory_status="descriptive", differences=stats(gains, True))


def cost_contrasts(public, rules):
    evidence, records = {}, []
    methods = (
        ("frozen_cost_vs_full", "standard", "standard", "frozen_core", "full_model"),
        ("latent_cost_vs_standard", "latent_q8", "standard", "full_model", "full_model"),
    )
    budget = CUTS[-1][2]
    for task in TASKS:
        evidence[task] = {}
        for label, method, comparator, scope, other_scope in methods:
            row = []
            for seed in SEEDS:
                costs = []
                for arm, mask in ((method, scope), (comparator, other_scope)):
                    trials = [public[(task, mask, arm, tier)][seed] for tier, _, _ in CUTS]
                    costs.append(next((r["budget"] for r in trials if r["validation_target_reached"]), None))
                found, reference = costs
                saving = 1 - found / (reference or budget) if found is not None else None
                win = saving is not None and saving > 0.20
                row.append(dict(benchmark=task, contrast=label, seed=seed, proposed_cost=found, comparator_cost=reference,
                                proposed_censored=found is None, comparator_censored=reference is None,
                                final_budget=budget, saving_or_censored_lower=saving, strict_win=win))
            evidence[task][label] = dict(n=len(row), wins=sum(r["strict_win"] for r in row),
                                        required_pairs=rules["paired_trials_per_method_test"],
                                        required_wins=rules["minimum_method_wins"], confirmatory_status="descriptive",
                                        proposed_hits=sum(not r["proposed_censored"] for r in row),
                                        comparator_hits=sum(not r["comparator_censored"] for r in row))
            records.extend(row)
    return evidence, records


def recovery(rules):
    path = EVIDENCE / "es-transformer"
    with verified_archive(path / "es-transformer-audit.zip", path / "SHA256SUMS") as archive:
        points = [r for r in map(json.loads, archive.read("main-recovery.jsonl").splitlines()) if r["mode"] == "latent_q8"]
        common = {r["evaluations"] for r in points}
        assert len(points) == 8 and len(common) == 1
        n = common.pop()
        standard = {r["start"]: r for r in map(json.loads, archive.read("matched-recovery.jsonl").splitlines())
                    if r["method"] == "standard_evolution" and r["evaluations"] == n}
    pairs = []
    for run in sorted(points, key=lambda x: x["root"]):
        baseline = standard[run["root"]]["q8"]["raw_exact"]
        latent = run["curve"][-1]["validation"]["q8"]["raw_exact"]
        pairs.append(dict(start=run["root"], group=run["group"], evaluations=n, logits=n * 96,
                          standard=baseline, latent_q8=latent, gain=latent-baseline))
    return method_decision([r["gain"] for r in pairs], 0.10, rules), pairs


def public_summary(rows, rules):
    groups = {}
    for r in rows:
        key = tuple(r[k] for k in ("benchmark", "scope", "method", "tier"))
        groups.setdefault(key, {})[r["seed"]] = r
    report, deltas, all_scores = {}, [], {}
    for (task, scope, arm, tier), entries in groups.items():
        assert set(entries) == set(SEEDS)
        main = {k: stats([r[k] for r in entries.values() if r[k] is not None], k == "primary")
                for k in ("primary", "raw_exact", "pair_exact", "order_invariant_exact", "validation_combined",
                          "occupied", "qd", "search_active_seconds", "search_accounted_workspace_bytes",
                          "validation_active_seconds", "proposal_seconds", "parameter_update_seconds",
                          "discovery_head_readouts", "discovery_transformer_token_steps", "unique_q8")}
        report.setdefault(task, {}).setdefault(scope, {}).setdefault(tier, {})[arm] = main
        for baseline in ("random", "standard"):
            before = groups[(task, scope, baseline, tier)]
            endpoints = ("primary", "occupied", "discovery_head_readouts", "discovery_transformer_token_steps",
                         "search_active_seconds", "search_accounted_workspace_bytes", "unique_q8")
            differences = {endpoint: paired(before, entries, endpoint) for endpoint in endpoints}
            aggregate = {endpoint: stats(gains, True) for endpoint, gains in differences.items()}
            label = f"{task}/{scope}/{tier}/{arm}_vs_{baseline}"
            all_scores[label] = aggregate
            for i, seed in enumerate(SEEDS):
                deltas.append(dict(benchmark=task, scope=scope, tier=tier, method=arm, baseline=baseline, seed=seed,
                                   **{f"{endpoint}_difference": gains[i] for endpoint, gains in differences.items()}))
    hypotheses, records = {}, []
    for task, (tier, _, _) in itertools.product(TASKS, CUTS):
        stage = hypotheses.setdefault(task, {}).setdefault(tier, {})
        for label, arm, comparator, scope, other_scope, endpoint, margin in QUALITY:
            gains = paired(groups[(task, other_scope, comparator, tier)], groups[(task, scope, arm, tier)], endpoint)
            stage[label] = method_decision(gains, margin, rules)
            records += [dict(benchmark=task, tier=tier, contrast=label, seed=seed, endpoint=endpoint,
                             difference=d, margin=margin, strict_win=d > margin) for seed, d in zip(SEEDS, gains, strict=True)]
        stage["lowdim_vs_fp32"] = {"confirmatory_status": "unavailable", "reason": "W pilot improvement gate"}
    costs, cost_rows = cost_contrasts(groups, rules)
    damaged, damaged_rows = recovery(rules)
    return report, deltas, all_scores, hypotheses, records, costs, cost_rows, damaged, damaged_rows


def heldout_slots(heldout):
    by_slot = {}
    for r in heldout:
        by_slot.setdefault(r["slot"], []).append(r)
    deck = []
    for slot, observations in by_slot.items():
        assert len(observations) == 7
        base = next(r for r in observations if r["condition"] == "base")
        deck.append(dict(benchmark=base["benchmark"], slot=slot, role=base["role"], method=base["method"], scope=base["scope"],
                         model_id=base["model_id"], base_primary=base["primary"],
                         minimum_primary=min(r["primary"] for r in observations),
                         maximum_primary=max(r["primary"] for r in observations),
                         median_primary=median(r["primary"] for r in observations),
                         banks_passed=sum(r["passes"] for r in observations),
                         all_seven_pass=all(r["passes"] for r in observations)))
    return deck


def pack(path, work, files):
    with ZipFile(path, "w") as archive:
        for p in sorted(files):
            archive.writestr(ZipInfo(str(p.relative_to(work))), p.read_bytes(), compress_type=ZIP_DEFLATED)


def report(work, output, manifest_path, archive):
    output.mkdir(parents=True, exist_ok=True)
    manifest = load(manifest_path)
    rows = list(audit_runs(work))
    write_rows(output / "by-run.csv", rows)
    assert sha256((output / "by-run.csv").read_bytes()) == manifest["public_run_table_sha256"]
    groups, paired_rows, paired_stats, contrasts, contrast_rows, costs, cost_rows, damaged, damaged_rows = public_summary(rows, manifest["rules"])
    receipt, heldout, hold_work, held_pairs = audit_heldout(work, manifest_path)
    deck = heldout_slots(heldout)
    for filename, records in (
        ("paired-by-seed", paired_rows), ("registered-differences", contrast_rows), ("cost-to-target", cost_rows),
        ("recovery-comparison", damaged_rows), ("heldout-by-bank", heldout), ("heldout-by-model", deck),
        ("heldout-work", hold_work), ("heldout-paired-tags", held_pairs),
    ):
        write_rows(output / (filename + ".csv"), records)
    setup = [load(p)["trunk_setup_once"] for p in (work / "runs").glob("*/complete.json")]
    full = [r for r in rows if r["tier"] == "extended"]
    all_work = {
        "search_logical_logits": sum(r["discovery_logits"] for r in full),
        "validation_logical_logits": sum(r["validation_logits"] for r in full),
        "heldout_logical_logits": sum(r["logical_logits"] for r in hold_work),
        "search_physical": {k: sum(r[f"discovery_{k}"] for r in full) + sum(s[k] for s in setup) for k in WORK},
        "validation_physical": {k: sum(r[f"validation_{k}"] for r in full) for k in WORK},
        "heldout_physical": {k: sum(r[k] for r in hold_work) for k in WORK},
        "cache_hits": sum(r["q8_profiles"] + r["q8_legacy_profiles"] for r in full),
    }
    counters = {
        "unique_models": dict(Counter(r["benchmark"] for r in {r["benchmark"] + r["model_id"]: r for r in deck}.values())),
        "qualified_slots": [r["slot"] for r in deck if r["all_seven_pass"]],
        "search_bank_passes": sum(r["passes"] for r in heldout if r["role"] == "untrained_search"),
        "control_bank_passes": sum(r["passes"] for r in heldout if r["role"] != "untrained_search"),
    }
    files = ("pilot-resource.json", "search-resource.json", "validation-resource.json", "heldout-resource.json")
    resources = {name: load(work / name) for name in files}
    assert all(r["status"] == 0 for r in resources.values())
    write_shared(output / "summary.json", json_bytes(dict(
        rules=manifest["rules"], six_seed_groups=groups, paired_stats=paired_stats, registered_quality_and_coverage=contrasts,
        costs=costs, recovery_character=damaged, recovery_retrieval={"confirmatory_status":"unavailable"},
        heldout=counters, work=all_work, resources=resources,
    )))
    write_shared(output / "exposure.json", json_bytes(receipt))
    if archive:
        for task in TASKS:
            files = [p for d in (work / "runs").glob(f"{task}-*") for p in d.iterdir() if p.is_file()]
            pack(output / f"search-{task}.zip", work, files)
        pack(output / "heldout-audit.zip", work, [*list((work / "heldout").glob("*.json")), work / "exposure.json", work / "heldout-resource.json"])
        files = [p for folder in ("pilot", "scalar-pilot") for p in (work / folder).glob("*/*") if p.is_file()]
        files += [work / f"{phase}-resource.json" for phase in ("pilot", "search", "validation")]
        pack(output / "resource-audit.zip", work, files)
    print(f"Verified {len(rows)} public checkpoints and {len(heldout)} frozen held-out slot–bank results.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    report(args.work, args.output, args.manifest, args.pack)
