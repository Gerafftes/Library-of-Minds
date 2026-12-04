# Model and export reference

## Architecture

The model has 108,288 trainable parameters. Its two causal Transformer blocks each use four attention heads. Embedding width is 64, feedforward width is 128 and dropout is zero. The vocabulary has 256 byte tokens. The context holds 128 bytes. Token embeddings, position embeddings and the output head use separate weights.

## Reproducibility

Addresses range from `0` to `18446744073709551615`. NumPy's PCG64 uses all 64 bits. Embeddings follow a normal distribution with mean 0 and standard deviation 0.02. Projections use Xavier uniform. Biases start at 0 and LayerNorm scales at 1.

The hash covers parameter names, shapes, types and values. The same address reproduces the weights in the same environment.

## Decoding

Greedy decoding reads a UTF-8 prompt and picks one byte per step. Only the latest 128 bytes count. An empty prompt starts with `00`. **Valid UTF-8** allows only bytes that can complete a character within the remaining budget.

The same model, prompt, settings and environment reproduce the same bytes. Random weights usually yield meaningless text. Seeds cover a small part of the weight space. Complete Babel assigns a reversible address to every quantized weight combination.

## Load an export

**Export Weights** saves the address, version, hash and tensors. To verify a downloaded file, open **Import** in Explorer and select the file. The engine rebuilds the model from its address and checks the hash and every tensor against the rebuilt weights. Native Rust callers can use `mind_engine::import_model`. [Safetensors](https://github.com/safetensors/safetensors)

## Regenerate test fixtures

The independent NumPy and PyTorch reference produces the JSON fixtures used by Rust and browser tests. Tests read the checked-in fixtures. Python dependencies are only needed to regenerate them.

From the repository root, create and activate a virtual environment with Python 3.12 or later. These commands use macOS or Linux syntax.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r tests/reference/requirements.txt
python tests/reference/generate_python_reference.py
```

Each generator writes its JSON file to `tests/fixtures/`. [Pinned dependencies](../tests/reference/requirements.txt)
