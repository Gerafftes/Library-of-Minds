import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np
import torch
from safetensors import safe_open

from generator import export_model, generate_text, hash_weights
from model import CONTEXT_LENGTH, MAX_ADDRESS, VOCAB_SIZE, create_model
from visualization import visualize_weights


class ReproducibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_address_reproduces_weights_and_output(self) -> None:
        rng_state = torch.get_rng_state()
        first = create_model(MAX_ADDRESS)
        second = create_model("0xffffffffffffffff")
        self.assertTrue(torch.equal(rng_state, torch.get_rng_state()))
        self.assertEqual(hash_weights(first), hash_weights(second))
        for valid_utf8 in (False, True):
            with self.subTest(valid_utf8=valid_utf8):
                self.assertEqual(
                    generate_text(first, "Babel", 20, valid_utf8=valid_utf8),
                    generate_text(second, "Babel", 20, valid_utf8=valid_utf8),
                )

    def test_address_reproduces_in_another_process(self) -> None:
        script = """
import torch
from generator import generate_text, hash_weights
from model import create_model

torch.set_num_threads(1)
model = create_model(0x8000000000000000)
print(hash_weights(model))
print(generate_text(model, 'Babel', 20).hex())
"""
        output = subprocess.check_output(
            [sys.executable, "-c", script],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
        ).splitlines()
        model = create_model(1 << 63)
        self.assertEqual(output, [hash_weights(model), generate_text(model, "Babel", 20).hex()])

    def test_different_addresses_include_upper_bits(self) -> None:
        addresses = (0, 1, 1 << 32, 1 << 63, MAX_ADDRESS)
        hashes = {hash_weights(create_model(address)) for address in addresses}
        self.assertEqual(len(hashes), len(addresses))

    def test_invalid_addresses_are_rejected(self) -> None:
        for address in (-1, 1 << 64, "0x10000000000000000", "", "0xzz", True):
            with self.subTest(address=address), self.assertRaises(ValueError):
                create_model(address)

    @torch.inference_mode()
    def test_transformer_is_causal_and_has_expected_size(self) -> None:
        model = create_model(0)
        count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        self.assertEqual(count, 108_288)
        tokens = torch.tensor([[65, 66, 67, 68], [65, 66, 69, 70]])
        logits = model(tokens)
        self.assertEqual(logits.shape, (2, 4, VOCAB_SIZE))
        torch.testing.assert_close(logits[0, :2], logits[1, :2])
        self.assertFalse(torch.allclose(logits[0, 2:], logits[1, 2:]))

    @torch.inference_mode()
    def test_greedy_generation_uses_the_utf8_prompt_and_its_own_output(self) -> None:
        model = create_model(0)
        for prompt in ("A", "B", "Grüße"):
            with self.subTest(prompt=prompt):
                tokens = list(prompt.encode("utf-8"))
                first = model(torch.tensor([tokens]))[0, -1].argmax().item()
                second = model(torch.tensor([tokens + [first]]))[0, -1].argmax().item()
                self.assertEqual(generate_text(model, prompt, 2), bytes([first, second]))
        self.assertNotEqual(generate_text(model, "A", 1), generate_text(model, "B", 1))

    def test_context_limit_and_empty_prompt(self) -> None:
        model = create_model(42)
        suffix = "ä" * (CONTEXT_LENGTH // 2)
        self.assertEqual(len(suffix.encode("utf-8")), CONTEXT_LENGTH)
        self.assertEqual(generate_text(model, "ignored" + suffix, 3), generate_text(model, suffix, 3))
        self.assertEqual(generate_text(model, "", 3), generate_text(model, "\x00", 3))
        self.assertEqual(generate_text(model, "Babel", 0), b"")
        with self.assertRaises(ValueError):
            generate_text(model, "Babel", -1)

    def test_utf8_constraint_fits_complete_characters_to_the_token_budget(self) -> None:
        logits = torch.zeros(VOCAB_SIZE)
        logits[[0xF0, 0xE0, 0xC2, 0x80, 0x90, ord("A")]] = torch.arange(6, 0, -1, dtype=logits.dtype)
        model = Mock(return_value=logits.view(1, 1, -1))
        expected = (b"A", b"\xc2\x80", b"\xe0\xa0\x80", b"\xf0\x90\x80\x80")
        for size, output in enumerate(expected, start=1):
            with self.subTest(size=size):
                self.assertEqual(generate_text(model, "Babel", size, valid_utf8=True), output)
        self.assertEqual(generate_text(model, "Babel", 4), b"\xf0" * 4)

    def test_utf8_constraint_excludes_surrogates_and_out_of_range_code_points(self) -> None:
        for lead, invalid_tail, size in ((0xED, 0xA0, 3), (0xF4, 0x90, 4)):
            with self.subTest(lead=lead):
                logits = torch.zeros(VOCAB_SIZE)
                logits[lead] = 3
                logits[invalid_tail] = 2
                logits[0x80] = 1
                model = Mock(return_value=logits.view(1, 1, -1))
                result = generate_text(model, "Babel", size, valid_utf8=True)
                self.assertEqual(result[:2], bytes([lead, 0x80]))
                self.assertEqual(len(result.decode("utf-8")), 1)

    def test_export_rejects_another_address(self) -> None:
        with self.assertRaisesRegex(ValueError, "supplied v1 address"):
            export_model(create_model(7), 8)

    def test_export_contains_the_actual_weights(self) -> None:
        model = create_model(MAX_ADDRESS)
        restored = create_model(0)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "mind.safetensors"
            path.write_bytes(export_model(model, MAX_ADDRESS))
            with safe_open(path, framework="pt", device="cpu") as checkpoint:
                metadata = checkpoint.metadata()
                restored.load_state_dict({name: checkpoint.get_tensor(name) for name in checkpoint.keys()})

        self.assertEqual(int(metadata["address"]), MAX_ADDRESS)
        self.assertEqual(metadata["sha256"], hash_weights(model))
        self.assertEqual(hash_weights(restored), metadata["sha256"])
        self.assertEqual(generate_text(restored, "Babel", 8), generate_text(model, "Babel", 8))
        with torch.no_grad():
            restored.byte_head.bias[0] += 1
        self.assertNotEqual(hash_weights(restored), metadata["sha256"])

    def test_heatmap_shows_the_selected_weight_matrix(self) -> None:
        model = create_model(42)
        name = "blocks.layers.0.self_attn.in_proj_weight"
        heatmap = visualize_weights(model, name).data[0]
        expected = model.get_parameter(name).detach().numpy()
        np.testing.assert_array_equal(heatmap.z, expected)
        self.assertEqual(heatmap.zmin, -heatmap.zmax)


if __name__ == "__main__":
    unittest.main()
