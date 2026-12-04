# Model and export reference

## Architecture

The CPU model has 108,288 trainable parameters. Its two causal Transformer blocks each use four attention heads. Embedding width is 64, feedforward width is 128 and dropout is zero. The vocabulary has 256 byte tokens. The context holds 128 bytes. Token embeddings, position embeddings and the output head use separate weights.

## Reproducibility

Addresses range from `0` to `18446744073709551615`. NumPy's PCG64 uses all 64 bits. Embeddings follow a normal distribution with mean 0 and standard deviation 0.02. Projections use Xavier uniform. Biases start at 0 and LayerNorm scales at 1.

The hash covers parameter names, shapes, types and values. The same address reproduces the weights in the same environment. [Pinned dependencies](../requirements.txt)

## Decoding

Greedy decoding reads a UTF-8 prompt and picks one byte per step. Only the latest 128 bytes count. An empty prompt starts with `00`. **Valid UTF-8** allows only bytes that can complete a character within the remaining budget.

The same model, prompt, settings and environment reproduce the same bytes. Random weights usually yield meaningless text. Seeds cover a small part of the weight space. Complete Babel assigns a reversible address to every quantized weight combination.

## Load an export

**Export Weights** saves the address, hash and tensors with Rust's Safetensors library. Check a downloaded file from the project directory. [Safetensors](https://github.com/safetensors/safetensors)

```python
from safetensors import safe_open

from generator import hash_weights
from model import create_model

with safe_open("mind-0000000000000000.safetensors", framework="pt", device="cpu") as file:
    metadata = file.metadata()
    model = create_model(metadata["address"])
    assert hash_weights(model) == metadata["sha256"], "Address and weight hash disagree"
    model.load_state_dict({name: file.get_tensor(name) for name in file.keys()})

assert hash_weights(model) == metadata["sha256"]
```
