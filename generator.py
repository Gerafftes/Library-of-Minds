"""Greedy byte generation, weight fingerprints, and checkpoint export."""

import hashlib
import secrets

import torch
from safetensors.torch import save

from model import CONTEXT_LENGTH, Mind, create_model, parse_address


# These lead bytes need a tighter range to exclude overlong sequences, surrogates,
# and code points above U+10FFFF. The upper bounds are exclusive.
_FIRST_CONTINUATION = {
    0xE0: (0xA0, 0xC0),
    0xED: (0x80, 0xA0),
    0xF0: (0x90, 0xC0),
    0xF4: (0x80, 0x90),
}


def generate_random_address() -> int:
    return secrets.randbits(64)


def _next_utf8_byte(logits: torch.Tensor, pending: bytes, tokens_left: int) -> tuple[int, bytes]:
    if not pending:
        # Allow ASCII and lead bytes whose full sequence fits the remaining budget.
        lead_stop = (0xC2, 0xE0, 0xF0, 0xF5)[min(tokens_left, 4) - 1]
        allowed = logits.clone()
        allowed[0x80:0xC2] = -torch.inf
        allowed[lead_stop:] = -torch.inf
        token = allowed.argmax().item()
        return token, bytes([token]) if token >= 0xC2 else b""

    lead = pending[0]
    start, stop = 0x80, 0xC0
    if len(pending) == 1:
        start, stop = _FIRST_CONTINUATION.get(lead, (start, stop))
    token = start + logits[start:stop].argmax().item()

    if lead < 0xE0:
        width = 2
    elif lead < 0xF0:
        width = 3
    else:
        width = 4
    pending += bytes([token])
    return token, pending if len(pending) < width else b""


@torch.inference_mode()
def generate_text(model: Mind, prompt: str, max_tokens: int, *, valid_utf8: bool = False) -> bytes:
    """Return greedy output bytes, optionally constrained to complete UTF-8."""
    if max_tokens < 0:
        raise ValueError("max_tokens must be non-negative.")

    sequence = bytearray(prompt.encode("utf-8")[-CONTEXT_LENGTH:] or b"\x00")
    prompt_length = len(sequence)
    pending = b""
    for tokens_left in range(max_tokens, 0, -1):
        context = list(sequence[-CONTEXT_LENGTH:])
        token_ids = torch.tensor([context], dtype=torch.long, device="cpu")
        logits = model(token_ids)[0, -1]
        if valid_utf8:
            token, pending = _next_utf8_byte(logits, pending, tokens_left)
        else:
            token = logits.argmax().item()
        sequence.append(token)
    return bytes(sequence[prompt_length:])


def hash_weights(model: Mind) -> str:
    """Hash parameter names, shapes, dtypes, and little-endian tensor bytes."""
    digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        values = parameter.detach().cpu().numpy()
        values = values.astype(values.dtype.newbyteorder("<"), copy=False)
        digest.update(f"{name} {values.dtype.str} {values.shape}\n".encode("ascii"))
        digest.update(values.tobytes(order="C"))
    return digest.hexdigest()


def export_model(model: Mind, address: int | str) -> bytes:
    """Serialize weights, address, and hash in Safetensors format."""
    canonical_address = parse_address(address)
    fingerprint = hash_weights(model)
    if hash_weights(create_model(canonical_address)) != fingerprint:
        raise ValueError("These weights do not belong to the supplied v1 address.")
    metadata = {"address": str(canonical_address), "sha256": fingerprint}
    return save(model.state_dict(), metadata=metadata)
