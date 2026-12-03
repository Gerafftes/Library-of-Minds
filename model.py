"""CPU transformer and deterministic address-based initialization."""

import math

import numpy as np
import torch
from torch import nn


MAX_ADDRESS = (1 << 64) - 1
VOCAB_SIZE = 256
CONTEXT_LENGTH = 128
EMBEDDING_DIM = 64

_ADDRESS_ERROR = "Enter an unsigned 64-bit address in decimal or 0x hexadecimal."


def parse_address(address: int | str) -> int:
    if isinstance(address, str):
        value = address.strip()
        try:
            address = int(value, 16 if value.lower().startswith("0x") else 10)
        except ValueError as exc:
            raise ValueError(_ADDRESS_ERROR) from exc
    if isinstance(address, bool) or not isinstance(address, int):
        raise ValueError(_ADDRESS_ERROR)
    if not 0 <= address <= MAX_ADDRESS:
        raise ValueError(_ADDRESS_ERROR)
    return address


class Mind(nn.Module):
    """Two pre-norm self-attention blocks with a causal mask and a byte head."""

    def __init__(self, address: int) -> None:
        super().__init__()
        # Meta construction avoids consuming the global PyTorch RNG.
        factory = {"device": "meta", "dtype": torch.float32}
        self.token_embedding = nn.Embedding(VOCAB_SIZE, EMBEDDING_DIM, **factory)
        self.position_embedding = nn.Embedding(CONTEXT_LENGTH, EMBEDDING_DIM, **factory)
        block = nn.TransformerEncoderLayer(
            d_model=EMBEDDING_DIM,
            nhead=4,
            dim_feedforward=128,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
            **factory,
        )
        self.blocks = nn.TransformerEncoder(
            block,
            num_layers=2,
            norm=nn.LayerNorm(EMBEDDING_DIM, **factory),
            enable_nested_tensor=False,
        )
        self.byte_head = nn.Linear(EMBEDDING_DIM, VOCAB_SIZE, **factory)
        self.to_empty(device="cpu")
        self._initialize_parameters(address)

        mask = torch.ones(
            (CONTEXT_LENGTH, CONTEXT_LENGTH), dtype=torch.bool, device="cpu"
        ).triu(diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    @torch.no_grad()
    def _initialize_parameters(self, address: int) -> None:
        rng = np.random.Generator(np.random.PCG64(address))
        for name, parameter in self.named_parameters():
            if parameter.ndim == 1:
                # LayerNorm scales start at one. Biases start at zero.
                parameter.fill_(1.0 if name.endswith(".weight") else 0.0)
                continue

            if name in ("token_embedding.weight", "position_embedding.weight"):
                values = rng.normal(0.0, 0.02, size=tuple(parameter.shape))
            else:
                fan_out, fan_in = parameter.shape
                bound = math.sqrt(6.0 / (fan_in + fan_out))
                values = rng.uniform(-bound, bound, size=tuple(parameter.shape))
            parameter.copy_(torch.from_numpy(values.astype(np.float32)))

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        length = token_ids.size(1)
        positions = torch.arange(length, device=token_ids.device)
        hidden = self.token_embedding(token_ids) + self.position_embedding(positions)
        hidden = self.blocks(hidden, mask=self.causal_mask[:length, :length], is_causal=True)
        return self.byte_head(hidden)


def create_model(address: int | str) -> Mind:
    return Mind(parse_address(address)).eval()
