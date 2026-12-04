"""Check the published study against raw answers and canonical full winner addresses."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


def answers(profile):
    rows = profile["examples"]
    hits = sum(bytes(e["generated"]) == e["target"].encode("ascii") for e in rows)
    assert len(rows) == profile["task_count"]
    assert hits / len(rows) == profile["exact_rate"]
    return {e["prompt"] for e in rows}, {e["target"] for e in rows}


def main():
    path = Path(__file__).resolve().parents[1] / "docs/results/phase5-character-study.zip"
    with ZipFile(path) as bundle:
        assert bundle.testzip() is None
        study = json.loads(bundle.read("study.json"))
        screening = {r["archive"]: r["assessment"] for r in json.loads(bundle.read("initial-screen.json"))}
        outcomes = Counter()
        conditions = set()
        for row in study["trials"]:
            archive = json.loads(bundle.read(row["archive"]))
            config = archive["config"]
            key = row["experiment"], row["seed"], row["distribution"] if row["experiment"] == "A" else row["method"]
            assert key not in conditions
            conditions.add(key)
            width = 1000 if key[0] == "A" else 48
            assert len(archive["records"]) == archive["work"]["models"] == width
            assert len({r["id"] for r in archive["records"]}) == width
            assert archive["work"]["inference_calls"] == archive["work"]["target_bytes"] == 2 * width
            raw = bytes.fromhex(archive["winner_hex"])
            assert len(raw) == 108288
            model_id = hashlib.sha256(b"LOM-BABEL-Q8-V1\0" + raw).hexdigest()
            assert model_id == row["winner_id"] == archive["records"][archive["winner"]]["id"]
            assert config["family"] == "character" and config["benchmark_seed"] == 31
            assert archive["discovery"]["mean_log_probability"] == max(
                r["score"]["mean_log_probability"] for r in archive["records"]
            )
            previous = screening[row["archive"]]
            assessment = archive["assessment"]
            assert assessment["finalists"] == 30 and assessment["benchmark_seed"] == 41
            for split in ("validation", "held_out"):
                initial, final = previous[split], assessment[split]
                assert initial["model_id"] == model_id == final["model_id"]
                assert initial["task_count"] == 32 and final["task_count"] == 64
                old_prompts, old_targets = answers(initial)
                new_prompts, new_targets = answers(final)
                assert old_prompts.isdisjoint(new_prompts) and old_targets.isdisjoint(new_targets)
            assert assessment["held_out"]["exact_rate"] == row["C"]["test_exact"]
            outcomes[assessment["held_out"]["exact_rate"]] += 1
        assert len(conditions) == 30 and all(row["seed"] in (7, 73, 733) for row in study["trials"])
        assert outcomes == {0.0: 30}
    print("Verified 30 frozen submissions, full Q8 addresses, budgets, split separation and raw outcomes.")


if __name__ == "__main__":
    main()
