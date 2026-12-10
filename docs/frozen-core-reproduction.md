# Phase 7.1 frozen-core reproduction

## Protocol

We use the original NumPy initializer and PyTorch model from commit `3fec7fc252f40e00dcd262d7f8e61f34369c83d0`. Each model has 108,288 FP32 parameters, a 128-byte context, 256 output bytes and two causal Transformer blocks. John used Colab T4 with Python 3.13.16, PyTorch 2.14.1+cu130 and NumPy 2.4.6. Our reproduction uses CPU FP32. We check the pinned Python fixture's weight hashes, decoded bytes and logits before fitting. [John's experiment and reproduction code](https://discuss.huggingface.co/t/library-of-minds-a-library-of-babel-for-untrained-transformers/193117/3)

The pilot uses seed 226 for retrieval and then character selection. The remaining seeds are 7, 73, 733, 7333 and 73333. Within a task and seed, all arms start from the same FP32 weights and use the same NumPy PCG64 minibatch draws. Their seed is `initialization_seed + 9000`. PyTorch's seed is 0, dropout is zero and attention fast path is disabled. The optimizer is AdamW with default betas, epsilon and weight decay. Each trained arm takes 600 updates, batch size 64, learning rate 0.003 and last-position cross-entropy over 256 bytes. The fixed schedule selects the last checkpoint.

| Variant | Exact trainable names | Trained | Frozen |
| --- | --- | ---: | ---: |
| Untrained | Empty set | 0 | 108,288 |
| Output-only | `byte_head.weight`, `byte_head.bias` | 16,640 | 91,648 |
| Frozen Core | `token_embedding.weight`, `position_embedding.weight`, `byte_head.weight`, `byte_head.bias` | 41,216 | 67,072 |
| No Core | `token_embedding.weight`, `position_embedding.weight`, `byte_head.weight`, `byte_head.bias` | 41,216 | 67,072 |
| Full Training | All 30 named tensors | 108,288 | 0 |

Every name outside a variant's trainable set is frozen. This includes `blocks.norm.weight` and `blocks.norm.bias` in the first four arms. The No-Core control bypasses `blocks.layers.0` and `blocks.layers.1`, preserving the same final LayerNorm and readout. Its last position sees only the last byte and its absolute position. The archive marks its checkpoint `trained-no-core`. Its result uses the experimental bypass path.

### Data and metrics

Tags are enumerated deterministically in hexadecimal. Character selection uses `e1000|A=` with target `A` and all four values from `ABCD`. Retrieval uses `r1000|aAbB?b=` with target `B`. It enumerates all 12 ordered pairs of distinct values and both queries for each pair. Training tags `1000`–`10ff` supply 1,024 selection and 6,144 retrieval prompts. Each evaluation bank has 128 selection prompts or 768 retrieval prompts (384 query pairs).

| Bank | Tags | Change |
| --- | --- | --- |
| Seen | `1000`–`101f` | Training subset for descriptive comparison |
| John | `2000`–`201f` | Original base, delimiters, symbols and joint-shift banks |
| Validation | `3000`–`301f` | Fresh tags, original symbols and format |
| Fresh base | `4000`–`401f` | Fresh tags, original symbols and format |
| Fresh delimiters | `4000`–`401f` | Delimiters `[]` |
| Fresh position | `4000`–`401f` | Selection swaps the first tag character and the value. Retrieval reverses the order of the two key/value records. Byte count and delimiter positions stay fixed. |
| Fresh symbols | `4000`–`401f` | `ABCD` becomes `WXYZ` in inputs and targets |

Raw exact scores one unmasked greedy byte. Retrieval pair exact requires both answers for the same tag and two records. A predictor that always chooses the first displayed value scores 50% raw and 0% pair exact. Identical predictions across query flips and the first-displayed-value rate characterize that shortcut. Answer-alphabet mass and restricted argmax describe the readout separately from raw exact.

### Q8 decision

The canonical Rust codec converts the FP32 checkpoints at their final update. For Frozen Core only, a drop of more than five percentage points in raw exact or retrieval pair exact on the validation bank triggers the quantized-core follow-up for that task. A trigger on one seed runs the follow-up on all six seeds for the task. This variant starts with the seed's canonical Q8-decoded `blocks.*` tensors, freezes them and fits the same four interface tensors with the same minibatches. The held-out banks open after the validation decision and any follow-up training. This threshold follows the absolute scale of the [Phase 6 quantization check](reference-models.md#training).

## Reproduce

Run from a Git checkout with the [pinned Python environment](reference.md#regenerate-test-fixtures) and the [Rust and WebAssembly tools](../README.md#run-the-browser-app-locally). Choose an empty output directory. The quantized-core training command fits only tasks selected in `adaptation.json`.

```sh
study_dir=$(mktemp -d "${TMPDIR:-/tmp}/minds-phase7-1.XXXXXX")
cargo build --locked --release --manifest-path engine/Cargo.toml --example frozen_core_study
study_engine=engine/target/release/examples/frozen_core_study
python tests/reference/train_frozen_core.py "$study_dir" --seeds 226
python tests/reference/evaluate_frozen_core.py "$study_engine" "$study_dir" validation --seeds 226
python tests/reference/train_frozen_core.py "$study_dir" --seeds 7 73 733 7333 73333
python tests/reference/evaluate_frozen_core.py "$study_engine" "$study_dir" validation
python tests/reference/train_frozen_core.py "$study_dir" --quantized-core
python tests/reference/evaluate_frozen_core.py "$study_engine" "$study_dir" assessment
sh engine/build-wasm.sh
node tests/wasm-frozen-core-parity.mjs "$study_dir"
```

The paired minibatch arrays and dataset text are shared across arms. Each run contains `training.json`, its FP32 checkpoint, and a `.babel` file for each compatible model. Quantization reports record tensor names, offsets, scales, saturation counts and absolute errors. A `.babel` file includes the full address at bytes 16–108,303 inclusive and its 32-byte checksum after the address. `validation/` and `assessment/` contain native predictions and raw logits. Each `*.f32le` file is a row-major matrix of 256 little-endian `float32` values per prompt in dataset order. Byte IDs index the columns directly. `pytorch-parity.json` and `wasm.json` record cross-runtime checks. [Complete Babel format](complete-babel.md#identity-and-interchange)
