# Complete Babel

In Library of Minds, open **Complete Babel**. Pick a random mind, enter a short seed, paste a full hex address or import a `.babel` file. Explorer runs the model locally and shows its Q8 codes or FP32 inference weights.

## Address spaces

| Space | Version | Full address | Weight source |
| --- | --- | ---: | --- |
| Seed Library | `v1` | 64 bits | The existing NumPy-compatible PCG64 weight stream produces FP32 tensors. |
| Complete Babel | `babel-q8-v1` | 108,288 bytes | Each signed Q8 code comes directly from the address and decodes to FP32. |

Each address byte maps to one parameter. Its 256 values encode signed integers from −128 to +127 in two’s complement. Each scale is a fixed positive power of two, so encoding the decoded FP32 weights recovers every byte. The format covers all `256^108288 = 2^866304 ≈ 3.09 × 10^260783` weight combinations. A practical search samples a small subset.

## Frozen Q8 tensor order and scales

Offsets and lengths use bytes. Tensors are row-major, with column indices changing fastest. Both blocks use the same layout at offsets 24,576 and 58,048.

| Tensor or group | Offset | Shape or span | Scale |
| --- | ---: | --- | ---: |
| `token_embedding.weight` | 0 | 256 × 64 | 1/1024 |
| `position_embedding.weight` | 16,384 | 128 × 64 | 1/1024 |
| `blocks.layers.0.` | 24,576 | 33,472 bytes | See block layout |
| `blocks.layers.1.` | 58,048 | 33,472 bytes | See block layout |
| `blocks.norm.weight` | 91,520 | 64 | 1/64 |
| `blocks.norm.bias` | 91,584 | 64 | 1/256 |
| `byte_head.weight` | 91,648 | 256 × 64 | 1/256 |
| `byte_head.bias` | 108,032 | 256 | 1/256 |

| Block tensor suffix | Relative offset | Shape | Scale |
| --- | ---: | --- | ---: |
| `self_attn.in_proj_weight` | 0 | 192 × 64 | 1/256 |
| `self_attn.in_proj_bias` | 12,288 | 192 | 1/256 |
| `self_attn.out_proj.weight` | 12,480 | 64 × 64 | 1/256 |
| `self_attn.out_proj.bias` | 16,576 | 64 | 1/256 |
| `linear1.weight` | 16,640 | 128 × 64 | 1/256 |
| `linear1.bias` | 24,832 | 128 | 1/256 |
| `linear2.weight` | 24,960 | 64 × 128 | 1/256 |
| `linear2.bias` | 33,152 | 64 | 1/256 |
| `norm1.weight` | 33,216 | 64 | 1/64 |
| `norm1.bias` | 33,280 | 64 | 1/256 |
| `norm2.weight` | 33,344 | 64 | 1/64 |
| `norm2.bias` | 33,408 | 64 | 1/256 |

Decode by multiplying each signed code by its scale. To convert v1, divide each weight by its scale, round to nearest (ties to even), then clamp to `[−128, 127]`. Saturation counts codes that clamping changes. Conversion reports mean absolute, root mean square and maximum absolute weight errors. It compares last-position logits for the same prompt and runs greedy decoding separately on both models. The Q8 model gets its own identity.

The Python audit found zero saturated codes in 13,860,864 weights across 128 seeds (0 through 123, 829173624, `2^32`, `2^63` and `2^64 − 1`).

| Group | Parameters sampled | Largest magnitude | Quantization RMSE |
| --- | ---: | ---: | ---: |
| Embeddings | 3,145,728 | 0.10214547 | 0.000281995 |
| Projection, feedforward and output matrices | 10,485,760 | 0.21650608 | 0.001125524 |
| Biases | 188,416 | 0 | 0 |
| LayerNorm weights | 40,960 | 1 | 0 |

Both spaces use the same architecture, FP32 kernels and argmax byte order. Q8 bounds keep attention, residual and LayerNorm arithmetic finite. Distinct Q8 weight combinations can generate identical bytes.

## Identity and interchange

A full address is a 108,288-byte little-endian integer. Explorer’s Previous and Next wrap modulo `2^866304`. Hex displays 216,576 digits in byte order, starting at byte zero. The preview shows the prefix.

| `.babel` field | Length | Encoding |
| --- | ---: | --- |
| Magic and version | 16 bytes | ASCII `LOM-BABEL-Q8-V1` followed by NUL |
| Full address | 108,288 bytes | Raw Q8 codes |
| Checksum | 32 bytes | Binary SHA-256 of magic followed by raw address |

Model ID is the lowercase hex checksum. It identifies locally stored models. Weight Hash is the canonical FP32 hash of the decoded tensors. To reconstruct or exchange a model, use a full `.babel` file or raw hex address. Binary import checks magic, length and checksum before decoding. Changes to layout, scale, encoding or identity rules need a new address version. Seed Library links and exports keep their v1 meaning.

## Random generation and Search

**Full Random Mind** draws the full address through the browser from the OS random source. Independent uniform bytes give every weight combination equal probability. **Seeded Babel Mind** selects the first `babel-splitmix64-v1` address for a 64-bit seed. Each address consumes 13,536 little-endian words. For zero-based candidate `n`, apply the SplitMix64 finalizer to `seed + 0x9e3779b97f4a7c15 × (13,536n + 1)` using wrapping u64 arithmetic. Advance by the same increment per word. Supported candidate indices have distinct first words, so a seeded run reproduces its addresses without repeats.

In Search, choose **Complete Babel (Q8)**. Sample by seed or search sequentially from a full address. Sequential search increments from byte zero with carry and stops after all-`ff`. Exact Match and Probability Match use the same raw byte logits as v1. Exact hits reproduce the target bytes for that prompt. Probability ranks candidates by target likelihood.

Q8 snapshots send each retained address to the page once. Regular progress messages omit raw addresses. The 8 MiB address budget holds up to 77 results per run. IndexedDB stores the bytes so you can reopen a result. Version 2 Q8 JSON archives include full addresses and candidate metadata. Import checks Q8 bytes against each Model ID and also accepts version 1 Seed Library archives.

## Verification

To regenerate the fixture or run the Q8 audit, activate the reference environment. [Python setup](reference.md#regenerate-test-fixtures)

```bash
cargo test --locked --release --manifest-path crates/mind-engine/Cargo.toml
python tests/reference/generate_babel_reference.py --audit
python tests/reference/generate_babel_reference.py
sh scripts/build-wasm.sh
cargo run --locked --quiet --release --manifest-path crates/mind-engine/Cargo.toml --example babel_parity | node tests/wasm-babel-parity.mjs
```

The Python fixture decodes Q8 independently in NumPy and runs the PyTorch reference transformer. Native tests compare Model IDs, FP32 weight hashes, greedy bytes and logits against Python. Rust and WASM compare Q8 identities, FP32 logit bits, generated bytes and search results. Browser tests cover both model spaces, archive compatibility and Explorer.

## Benchmarks

Build with `cargo build --locked --release --manifest-path crates/mind-engine/Cargo.toml --example babel_bench`. Time address generation, decoding, inference and interchange with `crates/mind-engine/target/release/examples/babel_bench micro 250`. For one search workload, run `crates/mind-engine/target/release/examples/babel_bench search q8 exact 1000`. Prefix that command with `/usr/bin/time -l` on macOS to record peak resident memory.

### Native search measurements

One Rust 1.96 release process ran on an Apple M4 MacBook Air (16 GiB RAM, macOS 27.2.1). Each space used its versioned random sampler with seed 0, prompt `What is 2 + 2?`, target `4` and three retained candidates.

| Candidates | Mode | v1 seconds | Q8 seconds | v1 models/s | Q8 models/s | Peak RSS MiB v1 / Q8 | Exact hits v1 / Q8 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | Exact | 0.055 | 0.026 | 1,825 | 3,920 | 2.47 / 3.02 | 0 / 3 |
| 100 | Probability | 0.072 | 0.041 | 1,390 | 2,433 | 2.73 / 3.22 | 0 / 3 |
| 1,000 | Exact | 0.588 | 0.249 | 1,700 | 4,018 | 2.64 / 3.02 | 3 / 6 |
| 1,000 | Probability | 0.610 | 0.262 | 1,639 | 3,815 | 2.73 / 3.23 | 3 / 6 |
| 10,000 | Exact | 5.909 | 2.451 | 1,692 | 4,080 | 2.64 / 3.02 | 34 / 38 |
| 10,000 | Probability | 5.928 | 2.487 | 1,687 | 4,020 | 2.73 / 3.22 | 34 / 38 |

Q8 sampling changes the distributions of embeddings, matrices, biases and LayerNorm scales. For this one-byte answer, v1 hit 0.34% and Q8 hit 0.38%. Approximate 95% Wilson intervals were 0.24% to 0.47% and 0.28% to 0.52%, respectively. The 100- and 1,000-candidate runs were prefixes of the 10,000-candidate runs. One prompt and seed give limited evidence about hit rates elsewhere.

### Native operations

Means cover 250 iterations on the same Mac. Import and export run in memory. Full import includes validation and decoding. The v1 exporter reuses the known weight fingerprint. A `.babel` export computes its checksum. Inference generated 32 bytes from the same prompt at v1 address `226` and its Q8 conversion.

| Operation | Measured result |
| --- | ---: |
| v1 model generation | 387.6 µs |
| Seeded Babel address generation | 6.1 µs |
| OS-random full Babel address generation | 350.4 µs |
| Babel raw-address copy and FP32 decode | 9.4 µs |
| v1 / Q8 inference | 36,925 / 39,769 bytes/s |
| v1 Safetensors export / import | 25.0 / 1,297.8 µs |
| `.babel` binary export / import with decode | 211.1 / 210.1 µs |
| v1 Safetensors / `.babel` file size | 436,080 / 108,336 bytes |

At `226`, weight RMSE was 0.000988472 and maximum error was 0.001953118. No weights saturated. Initial logit RMSE was 0.023843 for the benchmark prompt. The outputs matched at 25 of 32 positions, including the first 8 bytes.

### Browser search measurements

With a production build and Playwright browsers installed, run `npm --prefix web run bench:babel`. The same Mac ran headless Chromium 159.0.8154.6 at 1,280 × 720 and WebKit 27.2 with an iPhone 13 profile at 390 × 664. Both used the native prompt, target, seed and retention. All 24 runs matched native Rust hit counts and retained address order.

| Candidates | Mode | Chromium active s v1 / Q8 | Chromium models/s v1 / Q8 | Mobile WebKit active s v1 / Q8 | Mobile WebKit models/s v1 / Q8 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 100 | Exact | 0.101 / 0.041 | 990 / 2,439 | 0.076 / 0.044 | 1,316 / 2,273 |
| 100 | Probability | 0.120 / 0.060 | 833 / 1,667 | 0.096 / 0.068 | 1,042 / 1,471 |
| 1,000 | Exact | 1.220 / 0.535 | 820 / 1,869 | 1.101 / 0.527 | 908 / 1,898 |
| 1,000 | Probability | 1.197 / 0.574 | 835 / 1,742 | 1.136 / 0.579 | 880 / 1,727 |
| 10,000 | Exact | 12.007 / 5.726 | 833 / 1,746 | 11.430 / 5.757 | 875 / 1,737 |
| 10,000 | Probability | 12.191 / 5.852 | 820 / 1,709 | 11.490 / 5.856 | 870 / 1,708 |

Each browser reused one search worker. Its allocated WASM heap started at 1.69 MiB in v1, grew to 2.125 MiB for Q8 and stayed there. Browser runtime and IndexedDB memory are separate. WebKit used a mobile profile on the Mac. Physical mobile measurements are pending.
