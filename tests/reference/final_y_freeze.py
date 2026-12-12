"""Freeze one public-development winner per method, mask and task before confirmation."""

import argparse
import itertools
import json
from pathlib import Path
import subprocess

from final_y_audit import ARMS, COMMITMENTS, EVIDENCE, PLAN, PREFLIGHT, PROTOCOL, ROOT, SCOPES, SEEDS, TASKS, VERSION
from final_y_audit import audit_runs, load, write_rows
from fitness_q import verified_archive
from recovery_t import q8
from train_frozen_core import json_bytes, sha256, write_shared

CONTROL = {
    "character": ("reference-character-full-226", "old-character-trained-frozen-core-226", "old-character-trained-output-only-226"),
    "retrieval": ("reference-retrieval-full-226", "reference-retrieval-frozen_core-226", "reference-retrieval-output_only-226"),
}


def git(revision):
    return subprocess.check_output(["git", "rev-parse", revision], cwd=ROOT, text=True).strip()


def freeze(work, output, search, assessor, search_commit, assessor_commit):
    rows = list(audit_runs(work))
    assert len(rows) == len(TASKS) * len(SCOPES) * len(ARMS) * len(SEEDS) * 2
    table = work / "public-by-run.csv"
    write_rows(table, rows)
    finalist_folder = output / "finalists"
    finalist_folder.mkdir(parents=True, exist_ok=True)
    slots = []

    def retain(task, method, scope, role, seed, identity, raw, source, public=None):
        prefix = method if role == "untrained_search" else role
        slot = f"{task}-{prefix}-{scope}"
        digest = sha256(raw)
        q8(raw, identity)
        write_shared(finalist_folder / (slot + ".babel"), raw)
        slots.append(dict(
            name=slot, benchmark=task, method=method, scope=scope, role=role, seed=seed, id=identity,
            address_sha256=digest, source=source, public_primary=public["primary"] if public else None,
            public_combined=public["validation_combined"] if public else None,
            selection_tier="main" if public else None, selection_budget=public["budget"] if public else None,
        ))

    for task, method, scope in itertools.product(TASKS, ARMS, SCOPES):
        candidates = [r for r in rows if (r["benchmark"], r["method"], r["scope"], r["tier"]) == (task, method, scope, "main")]
        assert {r["seed"] for r in candidates} == set(SEEDS) and len(candidates) == len(SEEDS)
        rank = lambda r: (-r["primary"], -r["validation_combined"], r["model_id"], r["seed"])
        winner = min(candidates, key=rank)
        source = winner["archive_member"]
        raw = (work / source).read_bytes()
        assert sha256(raw) == winner["address_sha256"]
        retain(task, method, scope, "untrained_search", winner["seed"], winner["model_id"], raw, source, winner)
    directory = EVIDENCE / "fitness-q"
    with verified_archive(directory / "fitness-q-audit.zip", directory / "SHA256SUMS") as archive:
        catalog = {r["name"]: r["model_id"] for r in json.loads(archive.read("cohort.json"))["models"]}
        for task in TASKS:
            for scope, name in zip(SCOPES, CONTROL[task], strict=True):
                member = f"models/{name}.babel"
                retain(task, "trained_reference", scope, "trained_reference", 226, catalog[name],
                       archive.read(member), f"fitness-q-audit.zip:{member}")
            root = f"runs/{task}-full_model-226/root.babel"
            retain(task, "seeded_root", "full_model", "untrained_control", 226,
                   load((work / root).with_name("complete.json"))["root_id"], (work / root).read_bytes(), root)
    assert len(slots) == 56 and len({s["name"] for s in slots}) == 56
    digest = lambda path: sha256(path.read_bytes())
    manifest = dict(
        version=VERSION, plan_sha256=digest(PLAN), benchmark_protocol_sha256=digest(PROTOCOL),
        preflight_sha256=digest(PREFLIGHT), commitments_sha256=digest(COMMITMENTS), commitments=load(COMMITMENTS),
        rules=load(PREFLIGHT)["rules"], search_binary_sha256=digest(search), assessor_sha256=digest(assessor),
        search_source_commit=git(search_commit), assessor_source_commit=git(assessor_commit),
        public_run_table_sha256=digest(table), selection="main_public_primary_then_combined_then_canonical_id",
        slots=slots,
    )
    write_shared(output / "finalists.json", json_bytes(manifest))
    print(f"Audited {len(rows)} public checkpoints and defined 56 canonical finalist slots.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("search", type=Path)
    parser.add_argument("assessor", type=Path)
    parser.add_argument("search_commit")
    parser.add_argument("assessor_commit")
    args = parser.parse_args()
    freeze(args.work, args.output, args.search, args.assessor, args.search_commit, args.assessor_commit)
