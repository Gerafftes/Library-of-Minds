"""Verify the frozen historical contrasts and reconstruct every Experiment X proposal."""

from bisect import bisect_right
from collections import Counter
import csv
import itertools
import json
from math import isclose, log

from generate_babel_reference import MAGIC, quantize
from generate_weight_reference import below, draws, structured_address
from model import create_model
from recovery_t import q8
from train_frozen_core import ROOT, sha256

TASKS = ("character", "retrieval")
SCOPES = ("full_model", "frozen_core", "output_only")
SEEDS = (226, 7)
ARMS = (
    "random", "standard", "map_original", "map_multi", "map_i10", "map_i25", "map_i50",
    "standard_multi", "map_multi_i25", "map_count", "map_strength", "map_balance",
    "map_fine", "map_answer", "map_combined",
)
RATES = {"random": 100, "map_i10": 10, "map_i25": 25, "map_i50": 50, "map_multi_i25": 25}
LAYOUTS = {
    "primary_10": (10, "diversity", "reaction"),
    "historical_5": (5, "diversity", "reaction"),
    "historical_20": (20, "diversity", "reaction"),
    "input_tv_10": (10, "diversity", "input_sensitivity"),
    "answer_10": (10, "answer_mass", "conditional_accuracy"),
    "position_10": (10, "diversity", "position_sensitivity"),
}
CHECKS = (1, 8, 20, 52, 104, 208)
N, LOGITS = 208, 152
GAMMA = 0x9E3779B97F4A7C15
LEGACY_CSV = ROOT / "docs/results/phase7-3/search-by-seed.csv"


def load(path):
    return json.loads(path.read_bytes())


def cell(profile, layout):
    side, x, y = LAYOUTS[layout]
    cuts = [i / side for i in range(1, side)]
    return side * bisect_right(cuts, profile[y]) + bisect_right(cuts, profile[x])


def ranking(event, combined=False):
    score = event["profile"]
    if combined:
        return -score["corrected"]["combined"], event["id"]
    return -score["legacy"]["primary"], -score["legacy"]["mean_target_log_probability"], event["id"]


def parent_index(key, seq, count):
    initial = (((key << 32) | seq) ^ 0x4D41502D5041524E) - GAMMA
    return below(draws(initial % 2**64), count)


def expected_dose(method, key, seq):
    if method == "map_count":
        return "count_108x8", 108, 8
    if method == "map_strength":
        return "strength_17x32", 17, 32
    if method in ("map_multi", "standard_multi", "map_multi_i25"):
        roll = parent_index(key ^ 0x4D554C54, seq, 10)
        if roll == 9:
            return "jump_5414x32", 5414, 32
        if roll >= 6:
            return "medium_108x16", 108, 16
    return "local_17x8", 17, 8


def mutate(raw, allowed, count, strength, seed):
    stream = draws(seed)
    ranks = set()
    for end in range(len(allowed) - count, len(allowed)):
        rank = below(stream, end + 1)
        ranks.add(end if rank in ranks else rank)
    result = bytearray(raw)
    requested = clipped = reflected = changed = l1 = 0
    for rank in sorted(ranks):
        i = allowed[rank]
        before = result[i] if result[i] < 128 else result[i] - 256
        magnitude = 1 + below(stream, strength)
        requested += magnitude
        delta = magnitude if below(stream, 2) else -magnitude
        want = before + delta
        after = max(-128, min(127, want))
        clipped += after != want
        if after == before:
            after = max(-128, min(127, before - delta))
            reflected += 1
        result[i] = after % 256
        changed += after != before
        l1 += abs(before - after)
    return result, dict(requested_q8_l1=requested, clipped_sites=clipped, reflected_sites=reflected,
                        rounded_sites=0, rounded_to_zero=0), changed, l1


def audit_history(work):
    with LEGACY_CSV.open() as stream:
        data = list(csv.DictReader(stream))
    historical = {}
    for row in data:
        if row["stage"] not in ("search", "search-main") or int(row["logical_calls"]) not in (9984, 99984):
            continue
        key = (row["benchmark"], row["scope"], int(row["root_seed"]), int(row["logical_calls"]), row["method"])
        assert key not in historical, key
        historical[key] = row
    pairs = []
    for task, scope, seed, cost in itertools.product(TASKS, SCOPES, (226, 7, 73, 733, 7333, 73333), (9984, 99984)):
        random = int(historical[(task, scope, seed, cost, "random_search")]["occupied"])
        maps = int(historical[(task, scope, seed, cost, "map_elites")]["occupied"])
        pairs.append(dict(benchmark=task, scope=scope, seed=seed, logits=cost, random_cells=random,
                          map_cells=maps, random_minus_map=random - maps))
    assert sum(r["logits"] == 99984 and r["random_minus_map"] > 0 for r in pairs) == 36
    replayed = 0
    for path in sorted(work.glob("historical-*.json")):
        for r in load(path):
            base = historical[(r["benchmark"], r["scope"], r["root_seed"], r["logical_calls"], r["method"])]
            assert r["stats"]["occupied"] == int(base["occupied"])
            assert r["stats"]["unique_addresses"] == int(base["unique_addresses"])
            assert isclose(r["stats"]["qd_score"], float(base["qd_score"]), abs_tol=1e-14)
            replayed += 1
    assert replayed == 8
    return pairs


def audit_validation(validation, winner, task):
    assert validation["id"] == winner["id"]
    observations = validation["bytes"]
    tags = 128 if task == "character" else 16
    targets = list(b"ABCD") if task == "character" else [
        byte for a in b"ABCD" for b in b"ABCD" if a != b for byte in (a, b, a, b)]
    assert validation["tags"] == tags and validation["logits"] == len(observations) == tags * len(targets)
    exact = [x == y for x, y in zip(observations, targets * tags, strict=True)]
    score = validation["scores"]
    assert isclose(score["raw_exact"], sum(exact) / len(exact), abs_tol=1e-14)
    if task == "retrieval":
        assert isclose(score["pair_exact"], sum(a and b for a, b in zip(exact[::2], exact[1::2])) / (len(exact) // 2), abs_tol=1e-14)
        groups = [all(exact[i:i+4]) for i in range(0, len(exact), 4)]
        assert isclose(score["order_invariant_exact"], sum(groups) / len(groups), abs_tol=1e-14)
    return score


def audit_arm(data, root, allowed, new_address, seen):
    method = data["method"]
    rate = RATES.get(method, 0)
    key = data["search_seed"]
    assert data["rate"] == rate
    trace = data["trace"]
    layout = {"map_fine": "historical_20", "map_answer": "answer_10"}.get(method, "primary_10")
    assert len(trace) == N
    needed = {t["origin"].get("parent_id") for t in trace} | {data["winner_id"]}
    retained = {}
    primary = {}
    population = []
    activity = {}
    visits = Counter()
    winner = None
    for seq, event in enumerate(trace):
        assert event["ordinal"] == seq + 1
        identity, origin, score = (event[k] for k in ("id", "origin", "profile"))
        seed = (key + seq * 0x9E3779B9) % 2**32
        if seq == 0:
            assert origin == {"operator": "root"}
            raw = root
        elif seq < 8 or ((seq - 8) * 13 + parent_index(key ^ 0x494D4D49, 0, 20)) % 20 < rate // 5:
            assert origin == {"operator": "warm_sample" if seq < 8 else "immigrant", "seed": seed}
            raw = new_address(seed)
        else:
            kind, edits, strength = expected_dose(method, key, seq)
            assert (origin["operator"], origin["seed"], origin["requested_count"], origin["strength"]) == (kind, seed, edits, strength)
            if method.startswith("standard"):
                slot = None
                parent = population[parent_index(key, seq, len(population))]
            else:
                options = sorted(activity)
                if method == "map_balance":
                    least = min(visits[k] for k in options)
                    options = [k for k in options if visits[k] == least]
                slot = options[parent_index(key, seq, len(options))]
                visits[slot] += 1
                parent = activity[slot]
            assert origin["active_parent_cell"] == slot and origin["parent_id"] == parent["id"]
            raw, audits, changed, magnitude = mutate(retained[parent["id"]], allowed, edits, strength, seed)
            assert audits == origin["audit"] and changed == origin["changed_codes"] and magnitude == origin["signed_l1"]
            assert event["parent_cell"] == parent["cell"]
            assert event["changed_legacy_bytes"] == sum(x != y for x, y in zip(score["legacy_bytes"], parent["profile"]["legacy_bytes"], strict=True))
        assert sha256(MAGIC + raw) == identity, (method, seq)
        if identity in needed:
            retained[identity] = raw if isinstance(raw, bytes) else bytes(raw)
        assert event["profile_cache_hit"] == (identity in seen)
        assert seen.setdefault(identity, score) == score
        counts = Counter(score["legacy_bytes"])
        assert sum(counts.values()) == 48
        entropy = -sum((n / 48) * log(n / 48) for n in counts.values()) / log(48)
        assert isclose(score["diversity"], entropy, abs_tol=1e-14)
        ix = cell(score, "primary_10")
        assert event["cell"] == ix and event["new_primary_cell"] == (ix not in primary)
        primary[ix] = min(primary.get(ix, event), event, key=ranking)
        assert event["occupied"] == len(primary)
        if method.startswith("standard"):
            if identity not in {p["id"] for p in population}:
                population = sorted(population + [event], key=ranking)[:8]
        elif method.startswith("map_"):
            active_ix = cell(score, layout)
            activity[active_ix] = min(activity.get(active_ix, event), event, key=lambda x: ranking(x, method == "map_combined"))
        winner = min(winner or event, event, key=lambda x: ranking(x, True))
    assert data["occupied"] == len(primary)
    assert data["elites"] == {str(ix): e["id"] for ix, e in primary.items()}
    assert data["unique_addresses"] == len({t["id"] for t in trace})
    assert data["winner_id"] == winner["id"]
    return winner, retained[winner["id"]]


def runs(work):
    parameters = [(name, tuple(param.shape)) for name, param in create_model(0).named_parameters()]
    roots = {seed: quantize(seed)[0] for seed in SEEDS}
    for task, scope, seed in itertools.product(TASKS, SCOPES, SEEDS):
        folder = work / f"runs/{task}-{scope}-{seed}"
        header = load(folder / "stratum.json")
        description = header["description"]
        root = roots[seed]
        assert q8((folder / "root.babel").read_bytes(), header["root"]) == root
        ranges, allowed, fixed = [], [], []
        cursor = 0
        for tensor, shape in parameters:
            size = 1
            for value in shape:
                size *= value
            end = cursor + size
            if tensor in description["mutable_tensors"]:
                allowed.extend(range(cursor, end))
                ranges.append((cursor, end))
            else:
                fixed.append(dict(tensor=tensor, sha256=sha256(root[cursor:end])))
            cursor = end
        assert header["frozen"] == fixed and len(allowed) == description["mutable_parameters"]
        assert (len(allowed), description["scope"]) == (dict(full_model=108288, frozen_core=41216, output_only=16640)[scope], scope)
        assert Counter(p["target"] for p in header["position_probes"]) == Counter({v: 2 for v in b"ABCD"})
        assert header["setup_transformer_calls"] == (LOGITS if scope == "output_only" else 0)
        samples, seen = {}, {}

        def new_address(sample_seed):
            if sample_seed not in samples:
                donor = structured_address("architecture_aware", sample_seed, parameters)
                projected = bytearray(root)
                for a, b in ranges:
                    projected[a:b] = donor[a:b]
                samples[sample_seed] = bytes(projected)
            return samples[sample_seed]

        warm = None
        for method in ARMS:
            data = load(folder / f"{method}.json")
            assert (data["benchmark"], data["scope"], data["initialization"], data["method"]) == (task, scope, seed, method)
            assert data["root_id"] == header["root"] and data["search_seed"] == 81000 + 16 * seed + (task == "retrieval")
            baseline = [t["id"] for t in data["trace"][:8]]
            warm = baseline if warm is None else warm
            assert baseline == warm
            winner, raw = audit_arm(data, root, allowed, new_address, seen)
            assert q8((folder / f"{method}.babel").read_bytes(), winner["id"]) == raw
            stats = audit_validation(load(folder / f"{method}.validation.json"), winner, task)
            work_counters = data["work"]
            cache = sum(t["profile_cache_hit"] for t in data["trace"])
            measured = N - cache
            observed = 0 if scope == "output_only" else measured
            assert work_counters == dict(candidates=N, logical_logits=N * LOGITS,
                                         logical_prompt_bytes=N * header["prompts_bytes_per_candidate"],
                                         profile_cache_hits=cache, physical_head_readouts=measured * LOGITS,
                                         transformer_calls=observed * LOGITS,
                                         transformer_prompt_bytes=observed * header["prompts_bytes_per_candidate"])
            yield data, winner, stats
