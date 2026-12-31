# Phase 7.1 frozen-core reproduction

## Protocol

We use the NumPy initializer and PyTorch model from commit `3fec7fc252f40e00dcd262d7f8e61f34369c83d0`. The model has two causal Transformer blocks and 108,288 FP32 parameters. Its context holds 128 bytes. It can output any of the 256 byte values.

John ran his experiments on a Colab T4. He used Python 3.13.16, PyTorch 2.14.1+cu130 and NumPy 2.4.6. We run in FP32 on a CPU. Before training, we check the Python fixture's weight hashes, decoded bytes and logits. [John's experiment and reproduction code](https://discuss.huggingface.co/t/library-of-minds-a-library-of-babel-for-untrained-transformers/193117/3)

The pilot uses seed 226. It runs retrieval first, then character selection. The remaining seeds are 7, 73, 733, 7333 and 73333. Within each task and seed, the variants share their starting FP32 weights and minibatches. NumPy PCG64 draws the batches with seed `initialization_seed + 9000`.

We set PyTorch's seed to 0 and disable the attention fast path. The model has zero dropout. AdamW uses its default betas, epsilon and weight decay. Each trained variant runs for 600 updates with a batch size of 64 and a learning rate of 0.003. Cross-entropy uses all 256 byte logits at the last position. We take the final checkpoint.

| Variant | Exact trainable names | Trained | Frozen |
| --- | --- | ---: | ---: |
| Untrained | Empty set | 0 | 108,288 |
| Output-only | `byte_head.weight`, `byte_head.bias` | 16,640 | 91,648 |
| Frozen Core | `token_embedding.weight`, `position_embedding.weight`, `byte_head.weight`, `byte_head.bias` | 41,216 | 67,072 |
| No Core | `token_embedding.weight`, `position_embedding.weight`, `byte_head.weight`, `byte_head.bias` | 41,216 | 67,072 |
| Full Training | All 30 named tensors | 108,288 | 0 |

We freeze every tensor outside the trainable set. In the first four variants, this includes `blocks.norm.weight` and `blocks.norm.bias`.

No Core skips `blocks.layers.0` and `blocks.layers.1`. It uses the same final LayerNorm and readout. Its prediction depends only on the last byte and that byte's absolute position. The checkpoint stage `trained-no-core` selects the experimental bypass path.

### Data and metrics

We enumerate the tags in hexadecimal. For character selection, `e1000|A=` asks for `A`. Each tag uses all four values in `ABCD`. For retrieval, `r1000|aAbB?b=` asks for `B`. Each tag uses all 12 ordered pairs of distinct values. Each pair gets both queries.

Training uses tags `1000` through `10ff`. That gives 1,024 selection prompts and 6,144 retrieval prompts. Each evaluation bank has 128 selection prompts or 768 retrieval prompts. The retrieval prompts form 384 query pairs.

| Bank | Tags | Change |
| --- | --- | --- |
| Seen | `1000`–`101f` | Training subset for descriptive comparison |
| John | `2000`–`201f` | Original base, delimiters, symbols and joint-shift banks |
| Validation | `3000`–`301f` | Fresh tags, original symbols and format |
| Fresh base | `4000`–`401f` | Fresh tags, original symbols and format |
| Fresh delimiters | `4000`–`401f` | Delimiters `[]` |
| Fresh position | `4000`–`401f` | Selection swaps the first tag character and the value. Retrieval reverses the order of the two key/value records. Byte count and delimiter positions stay fixed. |
| Fresh symbols | `4000`–`401f` | `ABCD` becomes `WXYZ` in inputs and targets |

Raw exact scores one greedy byte with the full vocabulary. Pair exact requires both answers for the same tag and records. Always choosing the first displayed value gives 50% raw exact and 0% pair exact. We count how often models pick that value and how often the answer stays the same when the query changes.

We also record probability mass on the answer alphabet. Restricted argmax picks the highest logit within that alphabet.

### Q8 decision

The canonical Rust codec converts the final FP32 checkpoints. The follow-up depends on Frozen Core's validation scores. A drop of more than five percentage points in raw exact or retrieval pair exact triggers it. One seed crossing the threshold triggers the follow-up for all six seeds of that task. We use the same scale for the threshold as in Phase 6. [Phase 6 quantization check](reference-models.md#training)

The follow-up would decode the seed's canonical Q8 `blocks.*` tensors and keep them frozen. It would train the same four interface tensors with the same minibatches. We evaluate the held-out banks after the validation decision and any follow-up training.

## Reproduction results

All 60 FP32 exact counts match John's published base results at the reported precision. We converted his rounded percentages back to counts. The archive records the hashes of our checkpoints. [John's results](https://discuss.huggingface.co/t/library-of-minds-a-library-of-babel-for-untrained-transformers/193117/3)

We ran on an Apple M4 with 16 GB of RAM and macOS 27.2.1. We used Python 3.14.5, PyTorch 2.15.0 and NumPy 2.5.5. The scores are medians across six seeds. Brackets give the minimum and maximum. [Per-seed counts and timing](results/phase7-1/by-seed.csv)

### Two-key associative retrieval

| Variant | John FP32 exact | Own FP32 exact | Own Q8 exact | Own FP32 pair exact | Own Q8 pair exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| Untrained | 0% | 0% | 0% | 0% | 0% |
| Output-only | 49.22% [44.01–52.21] | 49.22% [44.01–52.21] | 49.54% [48.44–51.17] | 4.43% [2.86–10.42] | 3.65% [3.12–10.42] |
| Frozen Core | 100% | 100% | 100% | 100% | 100% |
| No Core | 25% | 25% | — | 0% | — |
| Full Training | 100% | 100% | 100% | 100% | 100% |

Every Output-only prediction on the base bank is in `ABCD`. The same byte appears for both queries in a median 88.54% of FP32 pairs. In Q8, the median is 89.58%. The FP32 results match John's ranges. Pair exact runs from 2.86% to 10.42%. Repeated answers run from 83.59% to 96.09%.

Frozen Core and Full Training solve all 384 pairs at each seed, in FP32 and Q8. No Core returns the same byte for prompts with the same final byte and position. [Raw metrics](results/phase7-1/summary.json)

### Character selection

| Variant | John FP32 exact | Own FP32 exact | Own Q8 exact |
| --- | ---: | ---: | ---: |
| Untrained | 0% [0–6.25] | 0% [0–6.25] | 0% [0–6.25] |
| Output-only | 98.44% [90.63–100] | 98.44% [90.63–100] | 98.44% [91.41–100] |
| Frozen Core | 100% | 100% | 100% |
| No Core | 25% | 25% | — |
| Full Training | 100% | 100% | 100% |

Output-only has the same median exact score after quantization. The six Q8 checkpoints change 17 greedy predictions on the base bank. Frozen Core and Full Training get every base answer right at all six seeds in both formats.

## Generalization

The seen subset uses training prompts. The four fresh banks use the same held-out tags. Each changed bank varies one part of the prompt. Scores are medians across six seeds, in percent. Each cell gives FP32 first and Q8 second.

The CSV gives exact counts for each seed. It includes the training subset, John's test variations and the validation bank. [Per-seed counts](results/phase7-1/by-seed.csv)

### Retrieval pairs

| Bank | Untrained | Output-only | Frozen Core | No Core | Full Training |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seen | 0 / 0 | 6.90 / 5.73 | 100 / 100 | 0 / — | 100 / 100 |
| Fresh base | 0 / 0 | 3.52 / 3.26 | 100 / 100 | 0 / — | 100 / 100 |
| Fresh delimiters | 0 / 0 | 1.43 / 1.43 | 100 / 100 | 0 / — | 100 / 100 |
| Fresh record order | 0 / 0 | 1.17 / 1.17 | 0 / 0 | 0 / — | 0 / 0 |
| Fresh symbols | 0 / 0 | 0 / 0 | 0 / 0 | 0 / — | 0 / 0 |

On John's delimiter bank, Frozen Core matches his FP32 range of 91.93% to 100% raw exact. In Q8, it scores 91.80% to 100%. Full Training matches his FP32 range of 97.40% to 100%. It scores 96.22% to 100% in Q8.

When we change both tags and delimiters, Frozen Core pair exact ranges from 88.02% to 100% in FP32. In Q8, it ranges from 87.76% to 100%.

After swapping the records, Frozen Core's median raw exact drops to 0% in both formats. For Full Training, the medians are 6.64% in FP32 and 6.58% in Q8. Both variants solve zero pairs across all six seeds. We also count how often each model returns the other displayed value. The median is 100% for Frozen Core and 89.58% for Full Training. These medians are the same in both formats.

### Character selection exact

| Bank | Untrained | Output-only | Frozen Core | No Core | Full Training |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seen | 0 / 0 | 100 / 100 | 100 / 100 | 25 / — | 100 / 100 |
| Fresh base | 0 / 0 | 96.48 / 96.48 | 100 / 100 | 25 / — | 100 / 100 |
| Fresh delimiters | 0 / 0 | 76.95 / 76.17 | 100 / 100 | 25 / — | 100 / 100 |
| Fresh value position | 0 / 0 | 85.55 / 86.72 | 90.23 / 87.89 | 25 / — | 50.00 / 50.78 |
| Fresh symbols | 0 / 0 | 0 / 0 | 0 / 0 | 0 / — | 0 / 0 |

Moving the selected value gives a range of 25% to 100% for Frozen Core and Full Training in both formats. Every Frozen Core model scores 100% on John's delimiter-only bank.

The symbol test changes both the displayed value and the target byte. The trained variants score zero on both symbol banks. They also score zero on John's bank with changed symbols and delimiters. These tests measure transfer across both learned interfaces at once.

## Quantization and runtime checks

The 48 compatible checkpoints give 42 unique Q8 IDs. The two tasks share one untrained baseline per seed. The archive contains all 60 FP32 checkpoints, including the 12 No-Core controls.

Each frozen tensor has the same SHA-256 before training, after training and in the exported FP32 checkpoint. The canonical codec round-trips all 48 `.babel` files. Checkpoints marked `trained-no-core` use the native bypass control.

Both validation scores stay the same in all 12 Frozen Core runs. Each run stays below the threshold for follow-up training. On the assessment banks, Frozen Core loses at most 4.69 percentage points. That occurs at seed 7333 when the selection value moves. [Validation decision](results/phase7-1/adaptation.json)

Output-only loses 12.50 points at seed 7 on John's selection bank with changed delimiters. Full Training loses 14.84 points at seed 7333 when the selection value moves.

Frozen Core's median logit RMSE on the base banks is 0.0914 for retrieval and 0.0303 for selection. The codec clips 486 parameters across the compatible files. It clips 353 byte-head weights, 89 token embeddings and 44 position embeddings. The metrics include top-one agreement and logit errors. [Raw metrics](results/phase7-1/summary.json)

AdamW took 56.3 seconds in total. Median Frozen Core training time was 2.07 s for retrieval and 1.25 s for character selection.

Native Rust ran a median of about 4,270 FP32 and 4,351 Q8 retrieval prompts per second on the base bank. For selection, the medians were 7,308 FP32 and 7,307 Q8 prompts per second. We timed one full forward pass per prompt. Loading, scoring and file writes were outside the timed interval. The engine runs FP32 kernels after decoding Q8. [Per-seed timing](results/phase7-1/by-seed.csv)

PyTorch and native Rust agree on every greedy byte across 268,800 prompts. That includes the bypass controls. Their largest absolute FP32 logit difference is `5.01e-5`.

Native Rust and WASM match every Q8 logit bit and greedy byte across 215,040 rows. All 720 FP32 probes agree exactly. WASM ran on Node 22.23.4. It also checks Q8 model IDs and `.babel` round-trips. The standard WASM reference loader rejects No-Core files. [Runtime verification](results/phase7-1/wasm.json)

## Implications for Phase 7.2

The canonical Q8 space contains trained models that solve both tasks in the tested layouts. How often a search finds that behavior is still open. In Phase 7.2, track pair exact and the position change alongside raw exact. Pair exact measures whether the model answers both queries for the same records.

To test the two interfaces separately, change the input alphabet while keeping the target codebook fixed. Then change the target codebook while keeping the input alphabet fixed.

## Evidence downloads

The two archives contain all FP32 checkpoints and complete Q8 addresses. They include the dataset rows, minibatch indices and SHA-256 hashes for frozen tensors. You also get the quantization audits, predictions and 256 logits per prompt. Each address has its own `training.json` in the archive. The per-seed table lists the model ID.

Extract both archives into the same empty directory to replay the WASM check. [GitHub release and asset checksums](https://github.com/Gerafftes/Library-of-Minds/releases/tag/phase-7.1) · [SHA-256 sums](results/phase7-1/SHA256SUMS)

## Reproduce

Start from a Git checkout. Set up Python, Rust and the WebAssembly tools. [Pinned Python environment](reference.md#regenerate-test-fixtures) · [Rust and WebAssembly tools](../README.md#run-the-browser-app-locally)

Use an empty output directory. The quantized-core training command fits only tasks selected in `adaptation.json`.

```sh
study_dir=$(mktemp -d "${TMPDIR:-/tmp}/minds-phase7-1.XXXXXX")
cargo build --locked --release --manifest-path crates/mind-engine/Cargo.toml --example frozen_core_study
study_engine=crates/mind-engine/target/release/examples/frozen_core_study
python tests/reference/train_frozen_core.py "$study_dir" --seeds 226
python tests/reference/evaluate_frozen_core.py "$study_engine" "$study_dir" validation --seeds 226
python tests/reference/train_frozen_core.py "$study_dir" --seeds 7 73 733 7333 73333
python tests/reference/evaluate_frozen_core.py "$study_engine" "$study_dir" validation
python tests/reference/train_frozen_core.py "$study_dir" --quantized-core
python tests/reference/evaluate_frozen_core.py "$study_engine" "$study_dir" assessment
sh scripts/build-wasm.sh
node tests/wasm-frozen-core-parity.mjs "$study_dir"
```

The variants share dataset text and minibatch arrays. Each run has a `training.json` file and an FP32 checkpoint. Each compatible run also has a `.babel` file. The quantization reports list tensor names, offsets, scales, saturation counts and absolute errors. In a `.babel` file, the full address spans bytes 16 through 108,303 inclusive. A 32-byte checksum follows it. [Complete Babel format](complete-babel.md#identity-and-interchange)

`validation/` and `assessment/` contain native predictions and raw logits. The `*.f32le` files store one row per prompt, in dataset order. Each row has 256 little-endian `float32` values. Byte IDs index the columns. `pytorch-parity.json` and `wasm.json` record the runtime comparisons.
