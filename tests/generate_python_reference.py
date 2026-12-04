"""Capture stable outputs from the original Python engine for Rust and browser tests."""

import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generator import generate_text, hash_weights
from model import create_model


def main():
    torch.set_num_threads(1)
    cases = []
    for address in (0, 1, 1 << 32, 829173624, 1 << 63, (1 << 64) - 1):
        model = create_model(address)
        workload = [("Babel", 8, False), ("Grüße 🌍", 9, True)]
        if address == 0:
            workload.extend([("", 3, False), ("", 0, True), ("a" + "ä" * 64, 5, False)])
        if address == (1 << 64) - 1:
            # The 128-byte input window begins in the middle of a UTF-8 character.
            workload.append(("ä" + "x" * 127, 6, True))
        if address == (1 << 64) - 1:
            workload.append(("prefix 😀" + "ä" * 63, 4, False))
        generations = [
            dict(prompt=prompt, count=count, valid_utf8=valid_utf8,
                 bytes_hex=generate_text(model, prompt, count, valid_utf8=valid_utf8).hex())
            for prompt, count, valid_utf8 in workload
        ]
        forward = []
        if address in (0, 829173624, (1 << 64) - 1):
            tokens = [0, 65, 195, 164, 255]
            with torch.inference_mode():
                logits = model(torch.tensor([tokens]))[0].tolist()
            forward.append(dict(tokens=tokens, logits=logits))
        cases.append(dict(address=str(address), hash=hash_weights(model),
                          generations=generations, forward=forward))
    payload = dict(numpy=np.__version__, torch=torch.__version__, cases=cases)
    path = Path(__file__).with_name("fixtures") / "python-reference.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
