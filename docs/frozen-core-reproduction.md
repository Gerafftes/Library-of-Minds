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

## Reproduction results

All 60 FP32 exact counts on John's base banks matched his published results after converting the rounded percentages back to counts. The CPU run used an Apple M4 with 16 GB of RAM, macOS 27.2.1, Python 3.14.5, PyTorch 2.15.0 and NumPy 2.5.5. Matching counts establish the result at the reported precision. The archive records our own checkpoint hashes. Results below report the median across six seeds, with the minimum and maximum in brackets. [John's results](https://discuss.huggingface.co/t/library-of-minds-a-library-of-babel-for-untrained-transformers/193117/3) · [Per-seed counts and timing](results/phase7-1/by-seed.csv)

### Two-key associative retrieval

| Variant | John FP32 exact | Own FP32 exact | Own Q8 exact | Own FP32 pair exact | Own Q8 pair exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| Untrained | 0% | 0% | 0% | 0% | 0% |
| Output-only | 49.22% [44.01–52.21] | 49.22% [44.01–52.21] | 49.54% [48.44–51.17] | 4.43% [2.86–10.42] | 3.65% [3.12–10.42] |
| Frozen Core | 100% | 100% | 100% | 100% | 100% |
| No Core | 25% | 25% | — | 0% | — |
| Full Training | 100% | 100% | 100% | 100% | 100% |

Output-only puts every base prediction in `ABCD`. It repeats the same prediction across query flips on a median 88.54% of FP32 pairs and 89.58% of Q8 pairs. Its FP32 pair range of 2.86–10.42% and query-repeat range of 83.59–96.09% match John's report. Frozen Core and Full Training solve 384 of 384 pairs at each seed, before and after quantization. No Core emits a constant for all prompts sharing the final byte and position. [Raw metrics](results/phase7-1/summary.json)

### Character selection

| Variant | John FP32 exact | Own FP32 exact | Own Q8 exact |
| --- | ---: | ---: | ---: |
| Untrained | 0% [0–6.25] | 0% [0–6.25] | 0% [0–6.25] |
| Output-only | 98.44% [90.63–100] | 98.44% [90.63–100] | 98.44% [91.41–100] |
| Frozen Core | 100% | 100% | 100% |
| No Core | 25% | 25% | — |
| Full Training | 100% | 100% | 100% |

Output-only retains its median exact and makes 17 different greedy decisions across the six Q8 base checkpoints. Frozen Core and Full Training reproduce every base byte at all six seeds in both formats.

## Generalization

The seen subset describes fit to training prompts. The fresh banks use independent tags with matched changes across the four conditions. Tables report six-seed medians in percent. Within each cell, FP32 precedes Q8. The per-seed table includes unrounded counts, training-subset results, John's shift banks and validation. [Per-seed counts](results/phase7-1/by-seed.csv)

### Retrieval pairs

| Bank | Untrained | Output-only | Frozen Core | No Core | Full Training |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seen | 0 / 0 | 6.90 / 5.73 | 100 / 100 | 0 / — | 100 / 100 |
| Fresh base | 0 / 0 | 3.52 / 3.26 | 100 / 100 | 0 / — | 100 / 100 |
| Fresh delimiters | 0 / 0 | 1.43 / 1.43 | 100 / 100 | 0 / — | 100 / 100 |
| Fresh record order | 0 / 0 | 1.17 / 1.17 | 0 / 0 | 0 / — | 0 / 0 |
| Fresh symbols | 0 / 0 | 0 / 0 | 0 / 0 | 0 / — | 0 / 0 |

Frozen Core's raw accuracy on John's delimiter bank reproduces his FP32 range of 91.93–100%. The Q8 range is 91.80–100%. Full Training reproduces 97.40–100% FP32 and scores 96.22–100% in Q8. On fresh tags and changed delimiters, the Frozen Core pair range is 88.02–100% FP32 and 87.76–100% Q8. Swapping the two records reduces Frozen Core's median raw accuracy to 0% and Full Training's to 6.64% FP32 and 6.58% Q8. Both solve zero complete pairs across all six seeds after the swap. Frozen Core outputs the other displayed value on a median 100% of reversed-order prompts in both formats. Full Training does so on a median 89.58%.

### Character selection exact

| Bank | Untrained | Output-only | Frozen Core | No Core | Full Training |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seen | 0 / 0 | 100 / 100 | 100 / 100 | 25 / — | 100 / 100 |
| Fresh base | 0 / 0 | 96.48 / 96.48 | 100 / 100 | 25 / — | 100 / 100 |
| Fresh delimiters | 0 / 0 | 76.95 / 76.17 | 100 / 100 | 25 / — | 100 / 100 |
| Fresh value position | 0 / 0 | 85.55 / 86.72 | 90.23 / 87.89 | 25 / — | 50.00 / 50.78 |
| Fresh symbols | 0 / 0 | 0 / 0 | 0 / 0 | 0 / — | 0 / 0 |

Frozen Core and Full Training each span 25–100% after the selection value moves, in both formats. On John's delimiter-only bank all Frozen Core models reproduce 100%. The symbol change remaps both the displayed input and the target byte. The trained arms produce zero exact matches over both symbol banks and John's joint symbol-and-delimiter bank. These probes measure transfer across the learned input and output interfaces together.

## Quantization and runtime checks

The 48 compatible checkpoints yield 42 unique Q8 IDs. Six duplicate IDs are the paired untrained baselines shared between tasks. All 60 trained or untrained FP32 checkpoints, including the 12 No-Core controls, are archived. Every frozen tensor's before and after SHA-256 agrees with the exported FP32 checkpoint. All 48 `.babel` files round-trip through the canonical codec. The `trained-no-core` checkpoint stage requires the native bypass control.

On the validation bank all 12 Frozen Core runs have zero drop on both primary metrics. Across the assessment banks, the largest Frozen Core loss is 4.69 percentage points on moved-position character selection at seed 7333. The separate quantized-core follow-up therefore stayed outside the measured cohort. Two larger losses occur in other arms: 12.50 points for Output-only with John's selection delimiters at seed 7, and 14.84 points for Full Training on moved-position selection at seed 7333. Frozen Core's median base-logit RMSE is 0.0914 for retrieval and 0.0303 for selection. The codec clips 486 parameters over all compatible files: 353 byte-head weights, 89 token embeddings and 44 position embeddings. Top-one stability and logit changes are both recorded. [Validation decision](results/phase7-1/adaptation.json) · [Raw metrics](results/phase7-1/summary.json)

Total AdamW time was 56.3 seconds. Median Frozen Core training time was 2.07 s for retrieval and 1.25 s for character selection. In native Rust on the base banks, median Frozen Core throughput was approximately 4,270 FP32 and 4,351 Q8 retrieval prompts per second, and 7,308 FP32 and 7,307 Q8 selection prompts per second. These are single-prompt full-forward timings, with loading, output scoring and file writing outside the timed interval. The engine executes FP32 kernels after Q8 decoding. [Per-seed timing](results/phase7-1/by-seed.csv)

PyTorch and native Rust agree on every greedy byte across 268,800 prompts, including the bypass controls. The maximum absolute FP32 logit gap is `5.01e-5`. Native Rust and WASM (Node 22.23.4) match every Q8 logit bit and greedy byte across 215,040 rows. All 720 FP32 probes agree exactly. WASM also verifies the canonical Q8 identities, `.babel` round-trips and rejection of No-Core files through the standard reference loader. [Runtime verification](results/phase7-1/wasm.json)

## Implications for Phase 7.2

The canonical Q8 space contains trained witnesses for both tasks at the tested layout. Pair exact distinguishes query-sensitive retrieval from the head-only shortcut. Keep paired query flips and the position shift visible alongside raw exact when evaluating future searches. The symbol result tests both interface changes together. A future study can measure those changes independently by keeping either the input alphabet or the target codebook fixed. How often a search reaches one of these behaviors remains an empirical question.

## Evidence downloads

The two archives include all FP32 checkpoints, complete Q8 addresses, dataset rows, minibatch indices, per-tensor frozen SHA-256 checksums, quantization audits, predictions and 256 logits per prompt. Each address is paired with its `training.json` provenance in the archive and has an ID in the per-seed table. Extract both archives into the same empty directory to replay the WASM check. [GitHub release and asset checksums](https://github.com/Gerafftes/Library-of-Minds/releases/tag/phase-7.1) · [SHA-256 sums](results/phase7-1/SHA256SUMS)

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
