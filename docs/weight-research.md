# Weight research

The Research Lab samples and mutates complete `babel-q8-v1` addresses. Each of the 108,288 bytes specifies one signed weight in the existing tensor order. The ordinary Babel decoder, model ID and inference engine apply to every generated address. A seed reproduces one sample and the model ID verifies its reconstructed bytes. The seed space covers only a subset of the full address space. See [Complete Babel](complete-babel.md).

## Sampling distributions

The generator version is `research-distributions-v1`. Every method accepts an unsigned 64-bit seed. The uniform control uses a recorded seed so independent runs can reproduce the exact bytes.

| Method | Sampling rule |
| --- | --- |
| `uniform` | Draw 13,536 raw 64-bit words from NumPy-compatible PCG64. Store each word little-endian. Every Q8 byte value has the same nominal probability. |
| `seeded` | Use the first complete address produced by the Phase 4 `babel-splitmix64-v1` sampler for this seed. |
| `architecture_aware` | Draw embeddings from a zero-mean normal with standard deviation 0.02. Draw other matrices from a zero-mean Xavier normal with standard deviation `sqrt(2 / (rows + columns))`. Biases start at zero and LayerNorm gains at one. |
| `sparse` | Start with the architecture-aware sample for the same seed. Independently zero each matrix coefficient, including embeddings, with probability 0.75. Preserve every unmasked coefficient, bias and gain. |
| `layer_specific` | Draw embeddings from a zero-mean normal with standard deviation 0.012. Attention matrices use uniform bounds ±`0.75 × sqrt(3 / fan_in)`. Feed-forward matrices use a zero-mean normal with standard deviation `sqrt(1 / fan_in)`. Readout weights use uniform bounds ±`sqrt(1 / fan_in)`. Biases have normal standard deviation 0.01, or 0.005 in LayerNorm. LayerNorm gains vary around one with normal standard deviation 0.04. |
| `v1` | Generate the established FP32 Seed Library model and quantize it using the Phase 4 encoder. This comparison therefore measures the Q8 version of the v1 initialization. The Seed Library can run the original FP32 model at the same seed. |

Structured methods use the existing PCG64 normal and uniform samplers, FP32 rounding, tensor-specific Q8 scales and ties-to-even quantization. The sparse mask uses a second PCG64 stream seeded with `seed XOR 0x7370617273652d31`. Starting at the low bits of each word, each two-bit pair keeps a matrix entry when both bits are zero.

## Measurements

The model, four architectural layers and 30 tensors each expose the mean, population standard deviation, minimum, maximum, entrywise L1 norm and Euclidean norm of their decoded weights. Matrix tensors also report the Frobenius norm (the Euclidean norm), induced one-norm (largest absolute column sum) and infinity norm (largest absolute row sum). Tensor records include shape, canonical byte offset, layer, functional group and bias flag.

Each histogram has 256 integer counts, from code −128 at bin 0 to +127 at bin 255. Sign, zero and boundary fractions divide their counts by the number of parameters in the reported scope. Boundary occupancy measures how many codes equal −128 or +127. The source must retain FP32 values to establish whether quantization actually clipped them.

Output entropy depends on the input. The benchmark reports mean Shannon entropy in nats across greedy decoding steps, using the full 256-byte distribution at each step. Compare models on the same tasks and byte budgets when relating weight statistics to scores. An observed correlation describes that sample and task.

## Signed mutation

`signed-q8-mutation-v1` copies the parent address, samples distinct canonical indices and emits a sorted list of actual edits. Each edit contains the zero-based `index`, signed `before` and signed `after`. The child's model ID covers its complete address. Replaying all edits on the recorded parent reconstructs it exactly.

| Method | Eligible positions |
| --- | --- |
| `single` | One parameter in the selected tensors. |
| `multiple` | Any parameters in the selected tensors. |
| `layer` | Parameters in one uniformly selected architectural layer represented by the selected tensors. The four layers are embeddings, transformer block 0, transformer block 1 and readout (including final LayerNorm). |
| `bias` | All bias vectors, including attention projection biases and LayerNorm biases. |
| `layer_norm` | LayerNorm gains and biases in the blocks and the final LayerNorm. |
| `sparsity` | Nonzero codes whose absolute value is at most the configured strength. Each selected code becomes zero. |

`tensors` accepts exact canonical names. An empty array includes every tensor eligible for the method. The default `rate` is 0.001 (0.1%), `strength` is 8 Q8 units and `max_changes` is 108,288. The ordinary edit count is the selected scope size times the rate, rounded to the nearest integer with a minimum of one for a positive rate. The absolute cap applies after rounding. Sparse edits are further limited by the count of eligible nonzero entries. Empty or incompatible selections, an impossible sparse operation, zero rate, zero strength and a zero cap return an explicit error.

For regular edits, draw an integer magnitude in `1..=strength`, then a sign. Add the signed delta to the code using a wider integer and clamp to [−128, +127]. If an outward edit begins at the boundary, apply the same magnitude inward. This yields a distinct child and bounds every actual step by its strength. Selection uses SplitMix64, rejection sampling for bounded draws and Floyd sampling without replacement. Seeds, tensor order and the mutation version determine the full edit sequence.

## Verification

```bash
.venv/bin/python tests/generate_weight_reference.py
cargo test --locked --release --manifest-path engine/Cargo.toml --test research_weights
sh engine/build-wasm.sh
node tests/wasm-research-weights-parity.mjs
```

The independent Python fixture uses NumPy's PCG64 and the reference architecture, checks all six generator model IDs, and supplies exact indices, signed deltas and child IDs for three mutation cases. Native tests cover tensor restrictions, saturation at both signed bounds, replay, unchanged parents, rate rounding and decoded matrix norms. The browser build checks the same identities and edits against the Python fixture.
