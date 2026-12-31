# Weight research

The Research Lab samples and mutates complete `babel-q8-v1` addresses. Each holds 108,288 signed weights in standard tensor order, one byte per weight. Babel decodes and runs these addresses as usual. Each seed reproduces one sample. Seeds cover only part of the address space. The standard model ID verifies the bytes. See [Complete Babel](complete-babel.md).

## Sampling distributions

All `research-distributions-v1` methods take an unsigned 64-bit seed. The uniform control records its seed for byte-exact reproduction.

| Method | Sampling rule |
| --- | --- |
| `uniform` | Draw 13,536 raw 64-bit words from NumPy-compatible PCG64. Store each word little-endian. Every Q8 byte value has the same nominal probability. |
| `seeded` | Use the first complete address produced by the Phase 4 `babel-splitmix64-v1` sampler for this seed. |
| `architecture_aware` | Draw embeddings from a zero-mean normal with standard deviation 0.02. Draw other matrices from a zero-mean Xavier normal with standard deviation `sqrt(2 / (rows + columns))`. Biases start at zero and LayerNorm gains at one. |
| `sparse` | Start with the architecture-aware sample for the same seed. Independently zero each matrix coefficient, including embeddings, with probability 0.75. Preserve every unmasked coefficient, bias and gain. |
| `layer_specific` | Draw embeddings from a zero-mean normal with standard deviation 0.012. Attention matrices use uniform bounds ±`0.75 × sqrt(3 / fan_in)`. Feed-forward matrices use a zero-mean normal with standard deviation `sqrt(1 / fan_in)`. Readout weights use uniform bounds ±`sqrt(1 / fan_in)`. Biases have normal standard deviation 0.01, or 0.005 in LayerNorm. LayerNorm gains vary around one with normal standard deviation 0.04. |
| `v1` | Generate the established FP32 Seed Library model and quantize it using the Phase 4 encoder. This comparison therefore measures the Q8 version of the v1 initialization. The Seed Library can run the original FP32 model at the same seed. |

Structured methods use PCG64 normal and uniform draws, FP32 rounding, per-tensor Q8 scales and ties-to-even quantization. The sparse mask seeds a second PCG64 stream with `seed XOR 0x7370617273652d31`. Read each word in two-bit pairs, lowest first. Only a zero pair keeps its entry.

## Measurements

Statistics cover the whole model, each of four layers and each of 30 tensors. Each reports decoded mean, population standard deviation, extrema, entrywise L1 and Euclidean norms. Matrices report the Frobenius (Euclidean) norm, largest absolute column sum (induced one-norm) and largest absolute row sum (infinity norm). Tensor records give shape, canonical byte offset, layer, functional group and bias flag.

Histograms count codes in 256 bins, from −128 (bin 0) to +127 (bin 255). Sign, zero and boundary fractions use the parameter count in scope. Boundary occupancy measures the fraction at either endpoint. Confirming clipping requires the original FP32 values.

The benchmark averages Shannon entropy in nats over greedy steps. Each step uses the full 256-byte distribution. Entropy depends on input. Match tasks and byte budgets across models. Score correlations apply only to the sample and task.

## Signed mutation

`signed-q8-mutation-v1` copies the parent and samples distinct canonical indices. It sorts actual edits by zero-based `index`, with signed `before` and `after` values. Replaying them on the recorded parent reproduces the child. Its ID covers the full address.

| Method | Eligible positions |
| --- | --- |
| `single` | One parameter in the selected tensors. |
| `multiple` | Any parameters in the selected tensors. |
| `layer` | Parameters in one uniformly selected architectural layer represented by the selected tensors. The four layers are embeddings, transformer block 0, transformer block 1 and readout (including final LayerNorm). |
| `bias` | All bias vectors, including attention projection biases and LayerNorm biases. |
| `layer_norm` | LayerNorm gains and biases in the blocks and the final LayerNorm. |
| `sparsity` | Nonzero codes whose absolute value is at most the configured strength. Each selected code becomes zero. |

Use exact canonical names in `tensors`, or an empty array for all eligible tensors. Defaults are `rate` 0.001 (0.1%), `strength` 8 Q8 units and `max_changes` 108,288. Multiply scope size by rate and round to the nearest integer, with at least one edit for a positive rate. Then apply the cap. Sparse edits also require eligible nonzero entries. Empty or incompatible selections, impossible sparse edits and zero rate, strength or cap return errors.

For regular edits, draw a magnitude in `1..=strength`, then a sign. Add in a wider integer and clamp to [−128, +127]. At a boundary, turn an outward step inward at the same magnitude. Every child differs from its parent. Strength bounds each step. Selection uses SplitMix64, rejection sampling for bounded draws and Floyd sampling without replacement. Seeds, tensor order and mutation version determine every edit.

## Verification

To regenerate the fixture, activate the reference environment. [Python setup](reference.md#regenerate-test-fixtures)

```bash
python tests/reference/generate_weight_reference.py
cargo test --locked --release --manifest-path crates/mind-engine/Cargo.toml --test research_weights
sh scripts/build-wasm.sh
node tests/wasm-research-weights-parity.mjs
```

The independent Python fixture uses NumPy PCG64 and the reference architecture. It checks all six generator model IDs and gives exact indices, signed deltas and child IDs for three mutations. Native tests cover tensor restrictions, both saturation bounds, replay, unchanged parents, rate rounding and decoded matrix norms. The browser checks IDs and edits against the same fixture.
