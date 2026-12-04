"""Capture search expectations using the independent Python Mind implementation."""

import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generator import generate_text, hash_weights
from model import CONTEXT_LENGTH, MAX_ADDRESS, create_model


def random_address(seed: int, position: int) -> int:
    value = (seed + 0x9E3779B97F4A7C15 * position) & MAX_ADDRESS
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MAX_ADDRESS
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MAX_ADDRESS
    return value ^ (value >> 31)


@torch.inference_mode()
def log_probability(model, prompt: str, target: bytes) -> float:
    context = list(prompt.encode("utf-8")[-CONTEXT_LENGTH:] or b"\x00")
    score = 0.0
    for token in target:
        logits = model(torch.tensor([context[-CONTEXT_LENGTH:]]))[0, -1].double()
        score += torch.log_softmax(logits, dim=-1)[token].item()
        context.append(token)
    return score


def record(name, prompt, target, strategy, address, mode, budget, max_results):
    config = dict(prompt=prompt, target=target, strategy=strategy, address=str(address),
                  mode=mode, budget=budget, max_results=max_results)
    target_bytes = target.encode("utf-8")
    candidates = []
    for position in range(1, budget + 1):
        candidate = random_address(address, position) if strategy == "random" else address + position - 1
        if candidate > MAX_ADDRESS:
            break
        model = create_model(candidate)
        greedy = generate_text(model, prompt, len(target_bytes))
        score = log_probability(model, prompt, target_bytes) if mode == "probability" else None
        candidates.append(dict(address=str(candidate), weight_hash=hash_weights(model),
                               position=position, generated_bytes=list(greedy),
                               exact_match=greedy == target_bytes, total_log_probability=score,
                               mean_log_probability=score / len(target_bytes) if score is not None else None))
    return dict(name=name, config=config, candidates=candidates)


def main():
    torch.set_num_threads(1)
    cases = [
        record("exact-four", "What is 2+2?", "4", "sequential", 223, "exact", 8, 2),
        record("scored-four", "What is 2+2?", "4", "sequential", 223, "probability", 8, 3),
        record("random-empty-prompt", "", "é!", "random", 0xFEDCBA9876543210, "probability", 6, 3),
        record("rolling-window-at-u64-max", "ä" + "x" * 127, "é!", "sequential", MAX_ADDRESS - 2,
               "probability", 6, 2),
        record("unmatched-random", "Babel", "é!", "random", MAX_ADDRESS, "exact", 6, 1),
    ]
    path = Path(__file__).with_name("fixtures") / "search-reference.json"
    payload = dict(numpy=np.__version__, torch=torch.__version__, cases=cases)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
