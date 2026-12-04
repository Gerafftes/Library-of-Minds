"""Reproduce the Phase 5 score fixture directly from the independent PyTorch model."""

import json
from pathlib import Path

import torch

from generate_babel_reference import ADDRESS_BYTES, decode, identity, seeded_address


CASES = [
    ("arithmetic", "What is 2+2?", "4"),
    ("arithmetic", "What is 3+4?", "7"),
    ("copy", "Copy [444]", "444"),
    ("copy", "Copy [414]", "414"),
]


@torch.inference_mode()
def measure(raw):
    model = decode(raw)
    examples = []
    log_sum = entropy_sum = 0.0
    byte_hits = exact = repeated = adjacent = byte_count = inference_calls = 0
    for family, prompt, target in CASES:
        expected = target.encode("ascii")
        greedy_context = list(prompt.encode("ascii"))
        forced_context = greedy_context.copy()
        generated = []
        logs, entropies = [], []
        for byte in expected:
            raw_logits = model(torch.tensor([greedy_context]))[0, -1].double()
            inference_calls += 1
            raw_distribution = torch.distributions.Categorical(logits=raw_logits)
            entropies.append(raw_distribution.entropy().item())
            output = int(raw_logits.argmax())
            generated.append(output)
            greedy_context.append(output)
            if len(expected) == 1:
                forced_logits = raw_logits
            else:
                forced_logits = model(torch.tensor([forced_context]))[0, -1].double()
                inference_calls += 1
            logs.append(torch.log_softmax(forced_logits, dim=-1)[byte].item())
            forced_context.append(byte)
        examples.append(dict(
            family=family, split="held_out", seed=11, round=0, prompt=prompt, target=target,
            generated=generated, exact_match=bytes(generated) == expected,
            mean_log_probability=sum(logs) / len(logs),
            mean_output_entropy=sum(entropies) / len(entropies),
        ))
        byte_hits += sum(a == b for a, b in zip(generated, expected))
        exact += bytes(generated) == expected
        repeated += sum(a == b for a, b in zip(generated, generated[1:]))
        adjacent += len(expected) - 1
        byte_count += len(expected)
        log_sum += sum(logs)
        entropy_sum += sum(entropies)
    # There are two equally frequent answers in each family, giving one unique cross-assignment.
    shuffled = sum(bytes(row["generated"]) == examples[i ^ 1]["target"].encode("ascii")
                   for i, row in enumerate(examples))
    scores = dict(
        task_count=len(examples),
        target_bytes=byte_count,
        inference_calls=inference_calls,
        exact_rate=exact / len(examples),
        mean_log_probability=log_sum / byte_count,
        byte_match_rate=byte_hits / byte_count,
        repetition_rate=repeated / adjacent,
        mean_output_entropy=entropy_sum / byte_count,
        shuffled_exact_rate=shuffled / len(examples),
        constant_exact_rate=0.5,
        random_exact_rate=0.5,
        uniform_byte_exact_rate=sum(256 ** -len(row["target"]) for row in examples) / len(examples),
    )
    return dict(model_id=identity(raw), examples=examples, expected=scores)


if __name__ == "__main__":
    torch.set_num_threads(1)
    constant = bytearray(ADDRESS_BYTES)
    constant[-256 + ord("4")] = 127
    fixture = dict(torch=torch.__version__, bias_four=measure(constant), seeded=measure(seeded_address(691, 2)))
    output = Path(__file__).parent.parent / "fixtures" / "benchmark-reference.json"
    output.write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")
