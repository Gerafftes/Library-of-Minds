# Complete Babel

Open **Complete Babel** in Library of Minds. Pick a full random mind, generate one from a short seed, paste a full hexadecimal address or import a `.babel` file. The Explorer can run each model locally and display either its Q8 tensor values or the FP32 values used for inference.

## Address spaces

| Space | Version | Full address | Weight source |
| --- | --- | ---: | --- |
| Seed Library | `v1` | 64 bits | The existing NumPy-compatible PCG64 weight stream produces FP32 tensors. |
| Complete Babel | `babel-q8-v1` | 108,288 bytes | Each signed Q8 code comes directly from the address and decodes to FP32. |

Every byte has 256 values. Interpreting each byte as a signed two's-complement integer is a bijection to the integers −128 through +127. The canonical tensor offsets assign each byte to exactly one parameter, and each scale is a fixed positive power of two. Encoding those decoded FP32 weights therefore reproduces the original bytes exactly. The Cartesian product of the 108,288 byte positions has `256^108288 = 2^866304 ≈ 3.09 × 10^260783` elements. The format covers the product by construction. A practical search checks a small subset.

## Frozen Q8 tensor order and scales

Tensors use row-major order. Offsets and lengths below are in bytes. Both blocks share the following layout in order, at offsets 24,576 and 58,048. Row indices vary more slowly than column indices.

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

Decoding multiplies the signed code by its scale. Conversion divides each v1 weight by the scale, rounds to nearest with ties to even, then clamps the integer to `[−128, 127]`. Saturation counts codes changed by clamping. The conversion displays mean absolute weight error, root mean square error and maximum absolute error. It also compares last-position logits for the same initial prompt and runs greedy decoding independently on both versions. The Q8 result has its own identity.

The 128-seed Python audit used seeds 0–123, 829173624, `2^32`, `2^63` and `2^64 − 1`. It checked 13,860,864 weights and found zero saturated codes with these scales.

| Group | Parameters sampled | Largest magnitude | Quantization RMSE |
| --- | ---: | ---: | ---: |
| Embeddings | 3,145,728 | 0.10214547 | 0.000281995 |
| Projection, feedforward and output matrices | 10,485,760 | 0.21650608 | 0.001125524 |
| Biases | 188,416 | 0 | 0 |
| LayerNorm weights | 40,960 | 1 | 0 |

The architecture and FP32 kernels remain the same for both spaces. Fixed Q8 bounds keep attention, the residual stream and LayerNorm arithmetic finite. The argmax uses the same byte ordering as the Seed Library. Different Q8 addresses can produce the same bytes and still represent different weight combinations.

## Identity and interchange

A complete address contains exactly 108,288 raw bytes. As an integer, it is little-endian. Previous and Next wrap modulo `2^866304` in the Explorer. The hexadecimal form contains 216,576 hex digits in byte order, beginning with byte zero. The visible address preview is a prefix of that form.

| `.babel` field | Length | Encoding |
| --- | ---: | --- |
| Magic and version | 16 bytes | ASCII `LOM-BABEL-Q8-V1` followed by NUL |
| Full address | 108,288 bytes | Raw Q8 codes |
| Checksum | 32 bytes | Binary SHA-256 of magic followed by raw address |

The **Model ID** is this checksum written in lowercase hex. The **Weight Hash** applies the existing canonical FP32 tensor hash to the decoded tensors. A Model ID is a lookup key for local storage. Reconstruction and exchange use the full bytes in a `.babel` file or raw hexadecimal text. The importer validates magic, length and checksum before decoding a binary file. A layout, scale, encoding or identity-rule change requires a new address version. Seed Library links and exports use their existing v1 interpretation.

## Random generation and Search

**Full Random Mind** draws the full address from the operating system's random source through the browser. Uniform independent bytes give equal probability to each weight combination. **Seeded Babel Mind** uses exactly the first address of the versioned `babel-splitmix64-v1` stream for the entered 64-bit seed. Each address consumes 13,536 words. At zero-based candidate `n`, its first word is the SplitMix64 finalizer of `seed + 0x9e3779b97f4a7c15 × (13,536n + 1)` with wrapping u64 arithmetic. Each following word advances by the same increment. Words use little-endian byte order. Distinct supported candidate indices have distinct first words, so they cannot duplicate an address within a run. A 64-bit seed gives a compact reproducible entry point into the much larger address space.

In Search, select **Complete Babel (Q8)** and choose the seeded sampler or sequential search from a complete address. Sequential search advances from byte zero with carry and stops after the all-`ff` address. Exact Match and Probability Match evaluate the same raw byte logits as v1. A response match describes the observed bytes for a specific prompt. A higher probability ranks candidates by the target's likelihood.

Q8 search snapshots transfer new retained addresses to the page only once per result and keep raw addresses out of regular progress messages. The 8 MiB raw result-address budget holds at most 77 complete addresses per run. Retained bytes are kept locally in IndexedDB and a model can be reopened from its result. Version 2 Q8 JSON archives carry full address bytes with the candidate metadata. Version 1 Seed Library archives still import. Imported Q8 address bytes are checked against the result's Model ID.

## Verification

```bash
cargo test --locked --release --manifest-path engine/Cargo.toml
.venv/bin/python tests/generate_babel_reference.py --audit
.venv/bin/python tests/generate_babel_reference.py
sh engine/build-wasm.sh
cargo run --locked --quiet --release --manifest-path engine/Cargo.toml --example babel_parity | node tests/wasm-babel-parity.mjs
```

The Python fixture decodes Q8 data independently with NumPy and runs the existing PyTorch reference transformer. Native tests compare Python's Model IDs, FP32 weight hashes, greedy bytes and logits. Rust and WASM also compare their Q8 identities, FP32 logit bits, the generated bytes and search results. The browser suite includes both model spaces, archive compatibility and the existing Explorer.

## Benchmarks

Build the native benchmark with `cargo build --locked --release --manifest-path engine/Cargo.toml --example babel_bench`. Run `engine/target/release/examples/babel_bench micro 250` for address, decode, inference and interchange timings, or `engine/target/release/examples/babel_bench search q8 exact 1000` for a single search workload. On macOS, `/usr/bin/time -l` around the latter records peak resident memory.

### Native search measurements

Apple M4 MacBook Air with 16 GiB RAM and macOS 27.2.1, Rust 1.96 release build, single process. Both searches used random seed 0, prompt `What is 2 + 2?`, target `4` and retention of three candidates. The address spaces use their respective versioned samplers.

| Candidates | Mode | v1 seconds | Q8 seconds | v1 models/s | Q8 models/s | Peak RSS MiB v1 / Q8 | Exact hits v1 / Q8 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | Exact | 0.055 | 0.026 | 1,825 | 3,920 | 2.47 / 3.02 | 0 / 3 |
| 100 | Probability | 0.072 | 0.041 | 1,390 | 2,433 | 2.73 / 3.22 | 0 / 3 |
| 1,000 | Exact | 0.588 | 0.249 | 1,700 | 4,018 | 2.64 / 3.02 | 3 / 6 |
| 1,000 | Probability | 0.610 | 0.262 | 1,639 | 3,815 | 2.73 / 3.23 | 3 / 6 |
| 10,000 | Exact | 5.909 | 2.451 | 1,692 | 4,080 | 2.64 / 3.02 | 34 / 38 |
| 10,000 | Probability | 5.928 | 2.487 | 1,687 | 4,020 | 2.73 / 3.22 | 34 / 38 |

Q8 sampling changes the distributions of embeddings, matrix values, biases and LayerNorm scales. For this one-byte answer the observed hit rates were 0.34% and 0.38%. The first 100 and 1,000 candidates are prefixes of the 10,000-model samples. Approximate 95% Wilson intervals for the large runs are 0.24–0.47% and 0.28–0.52%. This single prompt and seed provide limited evidence about a general difference in hit frequency.

### Native operations

Mean over 250 iterations on the same Mac. Import and export measure in-memory format operations, including validation and decoding for full model import. The existing v1 exporter reuses the known weight fingerprint. Exporting a `.babel` address computes its file checksum. Inference uses the v1 model at address `226` and its converted Q8 counterpart for the same prompt and 32 generated bytes.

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

For address `226`, the weight RMSE was 0.000988472 and the largest weight error was 0.001953118. No weights saturated. The initial logit RMSE was 0.023843 for the benchmark prompt. The generated outputs shared the first 8 bytes and 25 of their 32 positions in total.

### Browser search measurements

Run `npm --prefix web run bench:babel` with a production build and the Playwright browsers installed. The same Mac ran headless Chromium 159.0.8154.6 at 1,280 × 720 and WebKit 27.2 with an iPhone 13 profile at 390 × 664. Both repeated the native prompt, target, seed and retention. Hit counts and retained address order agreed with native Rust for all 24 browser runs.

| Candidates | Mode | Chromium active s v1 / Q8 | Chromium models/s v1 / Q8 | Mobile WebKit active s v1 / Q8 | Mobile WebKit models/s v1 / Q8 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 100 | Exact | 0.101 / 0.041 | 990 / 2,439 | 0.076 / 0.044 | 1,316 / 2,273 |
| 100 | Probability | 0.120 / 0.060 | 833 / 1,667 | 0.096 / 0.068 | 1,042 / 1,471 |
| 1,000 | Exact | 1.220 / 0.535 | 820 / 1,869 | 1.101 / 0.527 | 908 / 1,898 |
| 1,000 | Probability | 1.197 / 0.574 | 835 / 1,742 | 1.136 / 0.579 | 880 / 1,727 |
| 10,000 | Exact | 12.007 / 5.726 | 833 / 1,746 | 11.430 / 5.757 | 875 / 1,737 |
| 10,000 | Probability | 12.191 / 5.852 | 820 / 1,709 | 11.490 / 5.856 | 870 / 1,708 |

Each browser reused one search worker across the series. Allocated WASM linear memory started at 1.69 MiB in v1, then grew to 2.125 MiB for Q8 and stayed at that high-water mark. This measures the WASM heap. Browser runtime and IndexedDB memory are separate. The WebKit numbers come from the mobile profile on the Mac. Physical mobile measurements are pending.
