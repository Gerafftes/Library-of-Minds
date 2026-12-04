# Model and export reference

## Architecture

Each CPU model has 108,288 trainable parameters. Two causal Transformer blocks use four attention heads each, 64-dimensional embeddings, a feedforward dimension of 128, and zero dropout. The vocabulary has 256 byte tokens. The context holds 128 bytes. Token embeddings, position embeddings, and the output head have separate weights.

## Reproducibility

Addresses range from `0` to `18446744073709551615`. NumPy's PCG64 uses all 64 bits to initialize the weights. Embeddings use a normal distribution with mean 0 and standard deviation 0.02. Projection matrices use Xavier uniform. Biases start at 0 and LayerNorm scales at 1.

The hash covers parameter names, shapes, data types, and values. The same address produces the same weights in the same software environment. Direct dependencies are pinned in [requirements.txt](../requirements.txt).

## Decoding

The decoder reads a UTF-8 prompt and greedily picks one byte per step. It sees the most recent 128 bytes at most. An empty prompt starts with `00`. **Valid UTF-8** constrains each choice to bytes that can complete a character within the remaining budget.

The same model, prompt, and settings reproduce the output bytes in the same environment. Random weights usually produce meaningless text. The seeds cover a small part of the weight space. A full Babel version would assign a reversible address to every quantized weight combination.

## Load an export

**Export Weights** saves the address, hash, and tensors through the Rust library Safetensors. Run the example from the project directory with a downloaded file. [Safetensors](https://github.com/safetensors/safetensors)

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
