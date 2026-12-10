"""Verify Phase 7.3 archives and optionally regenerate the results tables and figures."""
import argparse
import bisect
import csv
import hashlib
import itertools
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

PLAN = Path(__file__).resolve().parents[1] / "docs/results/phase7-3/plan.json"
TASKS = ("character", "retrieval")
MASKS = {"full_model": 108288, "frozen_core": 41216, "output_only": 16640}
GROUPS = ("uniform_random", "seeded_random", "architecture_aware", "sparse_random")
METHODS = ("random_search", "standard_evolution", "map_elites")
BANKS = ("validation", "base", "delimiters", "position", "input_symbols", "target_coding", "both_symbols")
EDGES = [i / 10 for i in range(1, 10)]
MAGIC = b"LOM-BABEL-Q8-V1\0"
LABELS = {
    "uniform_random": "Uniform Q8", "seeded_random": "Seeded Q8", "architecture_aware": "Architecture-aware",
    "sparse_random": "Sparse", "trained_reference": "Trained controls",
    "random_search": "Random Search", "standard_evolution": "Standard Evolution", "map_elites": "MAP-Elites",
}


def read(path):
    return json.loads(path.read_text())


def reaction_pairs(task, rounds):
    """Match rows by fields. A reaction compares two rows with a single changed field."""
    alphabet = range(65, 69)
    if task == "character":
        rows = list(itertools.product(range(rounds), alphabet))
        targets = [row[1] for row in rows]
        return targets, {
            "relevant_value": [(i, j) for i, a in enumerate(rows) for j, b in enumerate(rows)
                               if i < j and a[0] == b[0]],
            "irrelevant_tag": [(i, j) for i, a in enumerate(rows) for j, b in enumerate(rows)
                               if b[0] == a[0] + 1 and a[1] == b[1]],
        }
    rows = [(tag, a, b, q) for tag in range(rounds) for a, b in itertools.permutations(alphabet, 2) for q in (1, 2)]
    targets = [row[row[3]] for row in rows]
    pairs = defaultdict(list)
    for i, left in enumerate(rows):
        for j, right in enumerate(rows):
            fields = [k for k in range(4) if left[k] != right[k]]
            if fields == [3] and i < j:
                pairs["query"].append((i, j))
            if fields == [left[3]]:
                pairs["relevant_value"].append((i, j))
            if fields == [3 - left[3]]:
                pairs["irrelevant_value"].append((i, j))
            if fields == [0] and right[0] == left[0] + 1:
                pairs["irrelevant_tag"].append((i, j))
    return targets, pairs


def check_profile(profile, sampling):
    targets, pairs = sampling
    greedy = profile["outputs"]
    assert len(greedy) == len(targets)
    n = len(greedy)
    frequencies = Counter(greedy)
    entropy = -sum((count / n) * math.log(count / n) for count in frequencies.values())
    assert math.isclose(entropy, profile["greedy_entropy"], abs_tol=1e-12)
    assert math.isclose(entropy / math.log(min(n, 256)), profile["output_diversity"], abs_tol=1e-12)
    assert profile["dominant_byte"] == min(frequencies, key=lambda b: (-frequencies[b], b))
    correct = [a == b for a, b in zip(greedy, targets, strict=True)]
    assert sum(correct) / n == profile["raw_exact"]
    assert {row["kind"] for row in profile["probes"]} == pairs.keys()
    rates = {}
    for row in profile["probes"]:
        probes = pairs[row["kind"]]
        assert row["pairs"] == len(probes)
        assert row["correct"] == sum(correct[i] and correct[j] for i, j in probes)
        assert row["changed_output"] == sum(greedy[i] != greedy[j] for i, j in probes)
        rates[row["kind"]] = row["correct"] / row["pairs"]
    assert math.isclose(statistics.mean(rates.values()), profile["correct_reaction_rate"], abs_tol=1e-12)
    assert rates.get("query") == profile["pair_exact"]


def check_archive(archive, profiles):
    atlas = archive["atlas"]
    assert atlas["archive_version"] == "behavioral-atlas-v1"
    assert atlas["bin_edges"] == EDGES
    suite = atlas["suite"]
    sampling = profiles[suite["benchmark"]]
    cells, models, work = (atlas[name] for name in ("cells", "models", "work"))
    assert sum(cell["count"] for cell in cells.values()) == work["candidates"]
    assert work["logical_calls"] == 48 * work["candidates"] <= atlas["logit_budget"]
    assert len(atlas["seen"]) == len(set(atlas["seen"])) <= work["candidates"]
    for model_id, model in models.items():
        address = bytes.fromhex(model["address"])
        assert len(address) == 108288 and hashlib.sha256(MAGIC + address).hexdigest() == model_id
        profile = model["profile"]
        assert profile["weight_sparsity"] == address.count(0) / len(address)
        check_profile(profile, sampling)
    for index, cell in cells.items():
        profile = models[cell["elite_id"]]["profile"]
        x = bisect.bisect_right(EDGES, profile["output_diversity"])
        y = bisect.bisect_right(EDGES, profile["correct_reaction_rate"])
        assert int(index) == y * 10 + x
        assert 0 < cell["first_logit"] <= work["logical_calls"] and cell["first_logit"] % 48 == 0
    if search := archive["search"]:
        scope = search["config"]["scope"]
        assert search["mask"]["mutable_parameters"] == MASKS[scope]
        assert work["transformer_calls"] == (48 if scope == "output_only" else work["readouts"])
        assert search["lineage"][-1]["ordinal"] == work["candidates"]
    return atlas


def mapping(root, plan, profiles):
    cells = []
    sizes = Counter()
    for folder in ("mapping-pilot", "mapping"):
        for path in sorted((root / folder).glob("*.json")):
            atlas = check_archive(read(path), profiles)
            benchmark = atlas["suite"]["benchmark"]
            group = atlas["group"]
            sizes[(folder, benchmark, group)] += atlas["work"]["candidates"]
            for index, cell in atlas["cells"].items():
                profile = atlas["models"][cell["elite_id"]]["profile"]
                quality = profile["raw_exact"] if profile["pair_exact"] is None else profile["pair_exact"]
                cells.append({"stage": folder, "benchmark": benchmark, "group": group, "archive": path.stem,
                              "cell": int(index), "models": cell["count"], "elite_id": cell["elite_id"],
                              "elite_quality": quality})
    for benchmark in TASKS:
        for group in GROUPS:
            assert sizes["mapping-pilot", benchmark, group] == 3000
            assert sizes["mapping", benchmark, group] == 6000
        assert sizes["mapping", benchmark, "trained_reference"] == 18
    assert sum(v for (stage, _, group), v in sizes.items() if stage == "mapping"
               and group in ("evolved", "frozen_core", "output_only")) == 14
    return cells


def search(root, plan, profiles):
    paired = defaultdict(list)
    rows, cells = [], []
    for folder in ("search-pilot", "search"):
        for cutoff in ("middle", "large"):
            for path in sorted((root / folder / cutoff).glob("*.json")):
                archive = read(path)
                check_archive(archive, profiles)
                config = archive["search"]["config"]
                if folder == "search-pilot":
                    key = (archive["atlas"]["suite"]["benchmark"], config["scope"], config["initialization_seed"])
                    paired[key].append([row["id"] for row in archive["search"]["lineage"][:config["initial_population"]]])
        for path in sorted((root / folder / "milestones").glob("*.json")):
            for milestone in read(path):
                view = milestone["view"]
                config = view["config"]
                work, stats = view["work"], view["stats"]
                assert work["logical_calls"] == milestone["requested"] // 48 * 48 == milestone["fitted"]
                qualities = [cell["quality"]["primary"] for cell in view["cells"].values()]
                assert stats["occupied"] == len(qualities) and stats["coverage"] == len(qualities) / 100
                assert math.isclose(stats["qd_score"], sum(qualities), abs_tol=1e-12)
                row = {"stage": folder, "benchmark": view["suite"]["benchmark"], "method": config["method"],
                       "scope": config["scope"], "root_seed": config["initialization_seed"],
                       "search_seed": config["search_seed"], "requested": milestone["requested"], **work,
                       **{key: value for key, value in stats.items() if key != "elite_qualities"},
                       "elite_qualities": "|".join(f"{value:.8g}" for value in sorted(qualities)),
                       "latest_first_logit": max(cell["first_logit"] for cell in view["cells"].values())}
                rows.append(row)
                for index, cell in view["cells"].items():
                    cells.append({key: row[key] for key in ("stage", "benchmark", "method", "scope", "root_seed", "requested")}
                                 | {"cell": int(index), "count": cell["count"], "first_logit": cell["first_logit"],
                                    "elite_quality": cell["quality"]["primary"], "improvements": cell["improvements"]})
    assert len(paired) == 6 and all(len(group) == 3 and group[0] == group[1] == group[2] for group in paired.values())
    counts = Counter((row["stage"], row["benchmark"], row["method"], row["scope"], row["requested"]) for row in rows)
    for key in itertools.product(TASKS, METHODS, MASKS):
        assert counts[("search-pilot", *key, 1000)] == 1
        for budget in plan["search"]["requested_logit_budgets"]:
            assert counts[("search", *key, budget)] == (2 if budget == 240_000 else 6)
    return rows, cells


def independent(root, plan):
    selection = read(root / "selected/selection.json")
    assert selection["seed"] == plan["independent"]["seed"] and selection["rounds"] == plan["independent"]["rounds"]
    comparisons = 7 * len(selection["entrants"])
    radius = math.sqrt(math.log(2 * comparisons / 0.05) / (2 * selection["rounds"]))
    assert comparisons == selection["comparisons"] and math.isclose(radius, selection["simultaneous_half_width"])
    rows = []
    for entrant in selection["entrants"]:
        name = f"{entrant['benchmark']}-{entrant['model_id']}"
        address = (root / "selected" / (name + ".babel")).read_bytes()
        assert len(address) == 108336 and address.startswith(MAGIC)
        assert hashlib.sha256(address[:-32]).digest() == address[-32:] == bytes.fromhex(entrant["model_id"])
        report = read(root / "independent" / (name + ".json"))
        assert report["comparisons"] == comparisons and report["seed"] == selection["seed"]
        for bank, result in zip(BANKS, [report["validation"], *report["held_out"]], strict=True):
            pair = entrant["benchmark"] == "retrieval"
            data = result["profile"]["examples"]
            assert len(data) == selection["rounds"] * (24 if pair else 4)
            assert result["suite"]["condition"] == ("base" if bank == "validation" else bank)
            correct = [row["generated"] == list(row["target"].encode()) for row in data]
            raw = statistics.mean(correct)
            pair_exact = statistics.mean(a and b for a, b in zip(correct[::2], correct[1::2], strict=True)) if pair else None
            primary = pair_exact if pair else raw
            assert raw == result["profile"]["exact_rate"] and pair_exact == result["metrics"]["pair_exact"]
            lo, hi = result["primary_interval"]
            assert math.isclose(lo, max(0, primary - radius)) and math.isclose(hi, min(1, primary + radius))
            score = lambda control: control["pair_exact" if pair else "exact"]
            controls = result["controls"]
            chance = max(1 / (16 if pair else 4), score(controls["constant"]), score(controls["random"]))
            rows.append(entrant | {"bank": bank, "primary": primary, "raw_exact": raw, "pair_exact": pair_exact,
                                  "lower_95": lo, "upper_95": hi, "constant": score(controls["constant"]),
                                  "random": score(controls["random"]), "position_control": score(controls["position"]),
                                  "clears_chance": lo > chance})
    assert sum("trained" in entrant["cohort"] for entrant in selection["entrants"]) == 36
    return selection, rows


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot(path, groups, counts, heading, unit="models"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    import numpy as np

    figure, grid = plt.subplots(2, len(groups), figsize=(3 * len(groups), 6.7), sharex=True, sharey=True,
                               layout="constrained", squeeze=False)
    colormap = plt.get_cmap("cividis").with_extremes(bad="#f0f1f3")
    norm = LogNorm(vmin=1, vmax=max(counts.values()))
    for y, benchmark in enumerate(TASKS):
        for x, group in enumerate(groups):
            ax = grid[y, x]
            data = np.array([counts[(benchmark, group, cell)] for cell in range(100)]).reshape(10, 10)
            ax.imshow(np.ma.masked_equal(data, 0), origin="lower", extent=[0, 1, 0, 1], cmap=colormap, norm=norm)
            ax.set(xticks=[0, .5, 1.0], yticks=[0, .5, 1.0])
            ax.set_xticks(np.arange(0, 1.1, .1), minor=True)
            ax.set_yticks(np.arange(0, 1.1, .1), minor=True)
            ax.grid(which="minor", color="#ffffff", linewidth=.4)
            ax.tick_params(which="minor", length=0)
            ax.set_title(f"{LABELS[group]}\n{(data > 0).sum()} cells · {data.sum():,} {unit}", fontsize=9, loc="left")
            if x == 0:
                ax.set_ylabel(("Character Selection" if y == 0 else "Two-Key Retrieval") + "\nCorrect input sensitivity")
    figure.supxlabel("Greedy output diversity")
    figure.suptitle(heading, weight="bold")
    figure.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=colormap), ax=grid, shrink=.76, label="Candidate count (log scale)")
    figure.savefig(path, dpi=160, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    plan = read(PLAN)
    profiles = {task: reaction_pairs(task, plan["discovery"][task + "_rounds"]) for task in TASKS}
    maps = mapping(args.root, plan, profiles)
    searches, discoveries = search(args.root, plan, profiles)
    selection, results = independent(args.root, plan)
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        for name, rows in [("mapping-cells", maps), ("search-by-seed", searches),
                           ("search-cells", discoveries), ("independent", results)]:
            write_csv(args.out / (name + ".csv"), rows)
        mapping_counts, search_counts = Counter(), Counter()
        for row in maps:
            if row["stage"] == "mapping":
                mapping_counts[row["benchmark"], row["group"], row["cell"]] += row["models"]
        for row in discoveries:
            if row["stage"] == "search" and row["requested"] == 100_000:
                search_counts[row["benchmark"], row["method"], row["cell"]] += row["count"]
        plot(args.out / "mapping.png", (*GROUPS, "trained_reference"), mapping_counts, "Behavioral mapping across weight distributions")
        plot(args.out / "search.png", METHODS, search_counts, "Paired search at 99,984 logical logits per run", "candidates")
    print(f"Verified {len(searches)} search milestones, {len(maps)} mapping cells and {len(results)} independent banks "
          f"across {len(selection['entrants'])} frozen model addresses.")


if __name__ == "__main__":
    main()
