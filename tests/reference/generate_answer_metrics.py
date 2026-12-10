"""Write independent FP64 reference values from fixed FP32 logit inputs."""

import json
import math
from pathlib import Path
import struct
import sys


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def logsumexp(values):
    high = max(values)
    return high + math.log(math.fsum(math.exp(value - high) for value in values))


def solve(default, changes, target):
    alphabet = list(b"ABCD")
    logits = [f32(changes.get(byte, default)) for byte in range(256)]
    scores = [logits[byte] for byte in alphabet]
    full = logsumexp(logits)
    subset = logsumexp(scores)
    target = ord(target)
    raw = max(range(256), key=logits.__getitem__)
    restricted = max(alphabet, key=logits.__getitem__)
    log_probabilities = [value - full for value in logits]
    probabilities = [math.exp(value) for value in log_probabilities]
    expected = dict(raw=raw, restricted=restricted, target=target,
                    exact=raw == target, conditional_accuracy=restricted == target,
                    target_log_probability=logits[target] - full,
                    log_answer_mass=subset - full,
                    log_conditional_target=logits[target] - subset,
                    answer_mass=math.exp(subset - full),
                    conditional_target_probability=math.exp(logits[target] - subset),
                    entropy=-math.fsum(p * log_p for p, log_p in zip(probabilities, log_probabilities)))
    return dict(default=f32(default), changes=list(changes.items()), alphabet=alphabet,
                target=target, expected=expected), probabilities


def fixture():
    preset = {ord(key): math.log(value) for key, value in zip("ABCD", (0.30, 0.25, 0.10, 0.05))}
    row_a, dist_a = solve(math.log(0.30 / 252), preset, "A")
    row_b, dist_b = solve(math.log(0.30 / 252), preset, "B")
    row_c, dist_c = solve(-11, {ord("B"): 6, ord("A"): 3, 224: 7}, "B")
    row_d, dist_d = solve(-7, {ord("B"): 6, ord("A"): 3, 224: 5}, "B")
    extreme, _ = solve(0, {65: -1001, 66: -1000, 67: -1002, 68: -1001}, "B")
    tied, _ = solve(0, {}, "A")
    rows = (row_a, row_b, row_c, row_d, extreme, tied)
    distributions = (dist_a, dist_b, dist_c, dist_d)
    pairs = ((0, 1), (0, 3), (2, 3), (3, 3))
    reactions = []
    for i, j in pairs:
        a = rows[i]["expected"]
        b = rows[j]["expected"]
        reactions.append(dict(indices=[i, j], raw_change=a["raw"] != b["raw"],
                              correct=a["exact"] and b["exact"],
                              tv=0.5 * math.fsum(abs(p - q) for p, q in zip(distributions[i], distributions[j]))))
    return (json.dumps(dict(rows=rows, reactions=reactions), separators=(",", ":")) + "\n").encode()


def same(actual, expected):
    if isinstance(expected, float):
        return math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12)
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(same(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(same(a, b) for a, b in zip(actual, expected))
    return actual == expected


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "fixtures" / "frozen-core-answer-metrics.json"
    if sys.argv[1:] == ["--check"]:
        assert same(json.loads(path.read_bytes()), json.loads(fixture())), "The Python metric reference has drifted."
    elif not sys.argv[1:]:
        path.write_bytes(fixture())
    else:
        sys.exit("Use --check to verify the generated fixture.")
