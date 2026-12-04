"""Check the published D–H evidence and optionally extract the parity fixtures."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs" / "results" / "phase6-guided-discovery.zip"
MAGIC = b"LOM-BABEL-Q8-V1\0"
METHODS = {"Random", "Evolution", "AdaptiveHill", "AdaptiveEvolution"}
SEEDS = {7, 73, 733, 7333, 73333}
PARTITIONS = {"validation", "interpolation", "extrapolation"}


def read_reports(archive, dir_name, exclude):
    for name in archive.namelist():
        if name.startswith(dir_name + "/") and name.endswith(".json") and Path(name).name not in exclude:
            yield Path(name).name, json.loads(archive.read(name))


def record_prompts(suites, result):
    suite = result["suite"]
    key = (suite["family"], suite["partition"])
    examples = result["profile"]["examples"]
    prompts = {row["prompt"] for row in examples}
    assert len(prompts) == len(examples) == result["profile"]["task_count"]
    assert all(len((r["prompt"] + r["target"]).encode()) <= 128 for r in examples)
    if key in suites:
        assert suites[key] == prompts
    suites[key] = prompts
    controls = result["controls"]
    assert controls["perfect_p_value"] <= controls["alpha"]
    assert 0 < controls["uniform_byte_expected"] <= controls["random_answer_expected"]
    assert 0 <= result["exact_ci95"][0] <= result["profile"]["exact_rate"] <= result["exact_ci95"][1] <= 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract-reference", type=Path)
    args = parser.parse_args()
    with ZipFile(ARCHIVE) as archive:
        load = lambda name: json.loads(archive.read(name))
        reference = load("D/frozen-design.json")
        training = load("reference/training.json")
        assert reference["rounds"] == 64 and reference["comparisons"] == 60
        d_tasks = {}
        evidence = defaultdict(dict)
        for file, value in read_reports(archive, "D", {"frozen-design.json", "parity.json"}):
            result = value["report"]
            record_prompts(d_tasks, result)
            suite = result["suite"]
            phase = file.removeprefix(suite["family"] + "-").removesuffix("-" + suite["partition"] + ".json")
            model = reference["finalists"][suite["family"]][phase]
            assert model["id"] == result["profile"]["model_id"]
            assert not value["disagreements"]
            evidence[suite["family"], phase][suite["partition"]] = result["qualified"]
        assert len(evidence) == 16 and len(d_tasks) == 15
        for family in training["models"]:
            for phase in ("trained_fp32", "trained_q8"):
                assert evidence[family, phase] == dict(validation=True, interpolation=True, extrapolation=False)
        assert evidence["arithmetic", "qat_q8"]["interpolation"]
        for stages in reference["finalists"].values():
            for model in stages.values():
                if model["file"].endswith(".babel"):
                    payload = archive.read("reference/" + model["file"])
                    assert payload.startswith(MAGIC)
                    assert len(payload) == 108_288 + len(MAGIC) + 32
                    assert hashlib.sha256(payload[:-32]).digest() == payload[-32:] == bytes.fromhex(model["id"])
        e = load("E/interventions.json")
        assert {p["origin"] for p in e["parents"]} == {"gradient_trained_q8", "random", "adaptive_evolution"}
        assert [len(p["arms"]) for p in e["parents"]] == [44, 55, 55]
        assert all(len(a["after"]) == 2 for p in e["parents"] for a in p["arms"])

        design = load("FG/search-design.json")
        stages = design["complete_suite_budgets"]
        assert stages == [96, 992, 9984, 100000]
        finalists = load("H/frozen-design.json")
        expected = {(seed, method): model for seed, method, model in finalists["finalists"]}
        assert finalists["comparisons"] == 60
        assert len(expected) == 20
        milestones = load("FG/milestones.json")
        assert len(milestones) == 80
        for row in milestones:
            assert row["budget"] in stages and row["work"]["inference_calls"] == row["budget"]
            assert row["work"]["guided"]["processed_tokens"] > row["budget"]
        h_tasks = {}
        h_run_count = 0
        for method in METHODS:
            for seed in SEEDS:
                name = f"{method}-{seed}.json"
                run = load("FG/" + name)
                work = run["work"]
                assert work["models"] == 3125 and work["inference_calls"] == stages[-1]
                identity = hashlib.sha256(MAGIC + bytes.fromhex(run["winner_hex"])).hexdigest()
                assert identity == run["records"][run["winner"]]["id"] == expected[seed, run["config"]["method"]]
                evaluation = load("H/" + name)["assessment"]
                assert len(evaluation["results"]) == 3 and not evaluation["exploratory"]
                assert {r["suite"]["partition"] for r in evaluation["results"]} == PARTITIONS
                for result in evaluation["results"]:
                    record_prompts(h_tasks, result)
                    assert result["profile"]["model_id"] == identity and not result["qualified"]
                    h_run_count += 1
        all_suites = [*d_tasks.values(), *h_tasks.values()]
        assert sum(map(len, all_suites)) == len(set().union(*all_suites))
        assert h_run_count == 60
        if args.extract_reference:
            args.extract_reference.mkdir(parents=True, exist_ok=True)
            data = archive.read("D/parity.json")
            (args.extract_reference / "parity.json").write_bytes(data)
            for name in {row["file"] for row in json.loads(data)}:
                assert Path(name).name == name
                (args.extract_reference / name).write_bytes(archive.read("reference/" + name))
    print("Phase 6 evidence checked: 5 reference families, 154 interventions, 80 search milestones, 60 finalist assessments.")


if __name__ == "__main__":
    main()
