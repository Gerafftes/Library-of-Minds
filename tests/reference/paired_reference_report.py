"""Recompute the paired reference results from archived predictions, without fitting or inference."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from final_y_audit import gate, write_rows
from final_y_report import stats
from paired_assessment import check_bank
from paired_reference import FRESH, PLAN, PRECISIONS, PREVIOUS, SEEDS, SLOTS, load, save, sha256
from retrieval_references import FP32_ATOL, rows

TAGS = 1024
SELECTION = TAGS * 4
GROUPS = TAGS * 12


def decision(groups, before, after, rules):
    lower, passes = gate("retrieval", TAGS, groups / GROUPS, rules)
    retained = 10 * (before - after) <= SELECTION
    return dict(retrieval_lower=lower, retrieval_pass=passes, selection_loss=(before - after) / SELECTION,
                retained=retained, joint_pass=passes and retained)


def retrieval_hits(predictions, labels):
    correct = (predictions == labels).reshape(TAGS, 12, 2, 2)
    return correct, correct.all(axis=(2, 3))


def breakdown(context, predictions, labels, correct):
    output = predictions.reshape(-1, 2, 2)
    targets = labels.reshape(-1, 2, 2)
    for i, order in enumerate(("ab", "ba")):
        hits = correct[:, :, i].reshape(-1, 2)
        guesses = output[:, i]
        first = targets[:, i, i]
        second = targets[:, i, 1 - i]
        yield dict(**context, order=order, groups=len(hits),
                   a_correct=int(hits[:, 0].sum()), b_correct=int(hits[:, 1].sum()),
                   pair_correct=int(hits.all(axis=1).sum()),
                   same_answer=int((guesses[:, 0] == guesses[:, 1]).sum()),
                   first_value_answers=int((guesses == first[:, None]).sum()),
                   second_value_answers=int((guesses == second[:, None]).sum()))


def replay(root, output):
    proof = load(root / "preflight.json")
    frozen = load(root / "frozen-cohort.json")
    access = load(root / "exposure.json")
    assert frozen["preflight_sha256"] == sha256((root / "preflight.json").read_bytes())
    assert access["manifest_sha256"] == sha256((root / "frozen-cohort.json").read_bytes())
    assert proof["protocol_sha256"] == sha256(PLAN.read_bytes())
    previous = PREVIOUS / "preflight.json"
    assert sha256(previous.read_bytes()) == proof["public_preflight_sha256"]
    rules = load(previous)["rules"]
    assert [pair["seed"] for pair in frozen["pairs"]] == list(SEEDS)
    table, orders, pairs, probes, deviations = [], [], [], [], []
    with ZipFile(root / "assessment.zip") as archive:
        assert len(archive.namelist()) == len(set(archive.namelist())) == 148
        assert archive.read("exposure.json") == (root / "exposure.json").read_bytes()
        controls = json.loads(archive.read("controls.json"))
        labels = {}
        for task in FRESH:
            raw = archive.read(task + ".json")
            assert sha256(raw) == controls[task]["bank_sha256"]
            bank = json.loads(raw)
            check_bank(bank, task, proof["fresh"][task])
            labels[task] = np.array([r["target"] for r in rows(bank)], dtype=np.uint8)
        assert controls["character"]["oracle"]["raw_exact"]["correct"] == SELECTION
        assert controls["retrieval"]["oracle"]["order_invariant_exact"]["correct"] == GROUPS
        assert controls["retrieval"]["fixed_position"]["order_invariant_exact"]["correct"] == 0

        for pair in frozen["pairs"]:
            seed = pair["seed"]
            assert [r["slot"] for r in pair["checkpoints"]] == list(SLOTS)
            for precision in PRECISIONS:
                results, selection = {}, {}
                for checkpoint in pair["checkpoints"]:
                    slot = checkpoint["slot"]
                    context = dict(seed=seed, slot=slot, precision=precision)
                    stem = f"{seed}-{slot}"
                    model_file = "checkpoints/" + stem + (".babel" if precision == "q8" else ".safetensors")
                    assert sha256((root / model_file).read_bytes()) == checkpoint[precision + "_sha256"]
                    identity = checkpoint["model_id"] if precision == "q8" else "fp32:" + checkpoint["fp32_weight_hash"]
                    native = {}
                    for task in FRESH:
                        key = f"{stem}-{precision}-{task}"
                        preds = np.frombuffer(archive.read(key + ".bin"), dtype=np.uint8)
                        evidence = json.loads(archive.read(key + ".json"))
                        assert preds.shape == labels[task].shape and evidence["identity"] == identity
                        assert evidence["parity"]["rows"] == 8 and evidence["parity"]["max_abs_logit_error"] <= FP32_ATOL
                        probes.append(evidence["parity"])
                        measured = evidence["evaluation"]
                        metric = "raw_exact" if task == "character" else "order_invariant_exact"
                        if task == "character":
                            selection[slot] = preds == labels[task]
                            primary = selection[slot].reshape(TAGS, 4)
                        else:
                            correct, primary = retrieval_hits(preds, labels[task])
                            orders.extend(breakdown(context, preds, labels[task], correct))
                            groups = int(primary.sum())
                            raw_hits = int(correct.sum())
                            pair_hits = int(correct.all(axis=3).sum())
                            assert raw_hits == measured["metrics"]["raw_exact"]["correct"]
                            assert pair_hits == measured["metrics"]["pair_exact"]["correct"]
                        assert measured["metrics"][metric] == dict(correct=int(primary.sum()), total=primary.size)
                        assert primary.mean(axis=1).tolist() == measured["tag_primary"]
                        if precision == "q8":
                            rust = evidence["native"]
                            native[task] = rust["metrics"][metric]["correct"]
                            if measured != rust:
                                deviations.append(key)
                    lower, passed = gate("retrieval", TAGS, groups / GROUPS, rules)
                    selection_hits = int(selection[slot].sum())
                    row = dict(**context, selection_correct=selection_hits, selection_rate=selection_hits / SELECTION,
                               retrieval_correct=groups, retrieval_rate=groups / GROUPS,
                               retrieval_lower=lower, retrieval_pass=passed, retrieval_95=100 * groups >= 95 * GROUPS,
                               raw_retrieval_correct=raw_hits, pair_correct=pair_hits,
                               native_selection=native.get("character"), native_retrieval=native.get("retrieval"),
                               model_id=identity, model_file=model_file)
                    table.append(row)
                    results[slot] = row
                before, after, direct = (results[s] for s in SLOTS)
                lost = int((selection["A-before"] & ~selection["A-final"]).sum())
                gained = int((~selection["A-before"] & selection["A-final"]).sum())
                assert lost - gained == before["selection_correct"] - after["selection_correct"]
                native_pass = None
                if precision == "q8":
                    native_pass = decision(after["native_retrieval"], before["native_selection"],
                                           after["native_selection"], rules)["joint_pass"]
                pairs.append(dict(seed=seed, precision=precision, selection_lost=lost, selection_gained=gained,
                                  **decision(after["retrieval_correct"], before["selection_correct"],
                                             after["selection_correct"], rules),
                                  native_joint_pass=native_pass,
                                  A_minus_B_retrieval=(after["retrieval_correct"] - direct["retrieval_correct"]) / GROUPS,
                                  A_minus_B_selection=(after["selection_correct"] - direct["selection_correct"]) / SELECTION))

    assert len(table) == 36 and len(orders) == 72 and len(pairs) == 12
    summary = dict(selection_denominator=SELECTION, retrieval_denominator=GROUPS, rules=rules,
                   native_probe_rows=sum(x["rows"] for x in probes),
                   max_logit_error=max(x["max_abs_logit_error"] for x in probes),
                   greedy_differences=sum(x["greedy_differences"] for x in probes),
                   native_q8_differences=deviations,
                   native_joint_pass_seeds=[p["seed"] for p in pairs if p["native_joint_pass"]])
    for precision in PRECISIONS:
        matched = [p for p in pairs if p["precision"] == precision]
        summary[precision] = dict(
            joint_pass_seeds=[r["seed"] for r in matched if r["joint_pass"]],
            retained_seeds=[r["seed"] for r in matched if r["retained"]],
            **{k: stats([p[k] for p in matched], True) for k in ("A_minus_B_retrieval", "A_minus_B_selection")},
        )
        for slot in SLOTS:
            group = [r for r in table if r["slot"] == slot and r["precision"] == precision]
            summary[precision][slot] = dict(
                selection=stats([r["selection_rate"] for r in group]),
                retrieval=stats([r["retrieval_rate"] for r in group]),
                retrieval_pass_seeds=[r["seed"] for r in group if r["retrieval_pass"]],
                retrieval_95_seeds=[r["seed"] for r in group if r["retrieval_95"]],
            )
    summary["reliable_both_precisions"] = {
        slot: all(r["retrieval_95"] for r in table if r["slot"] == slot) for slot in ("A-final", "B-final")
    }
    output.mkdir(parents=True, exist_ok=True)
    save(output / "summary.json", summary)
    for name, records in (("by-seed", table), ("by-query-order", orders), ("paired", pairs)):
        write_rows(output / (name + ".csv"), records)
    print("Verified 36 checkpoint/precision combinations and 72 order strata. Joint Q8 passes:",
          summary["q8"]["joint_pass_seeds"])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Python assertions must be enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    replay(args.root, args.output)
