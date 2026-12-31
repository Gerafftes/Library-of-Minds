# Phase 6 reference models

Trainable references use the same two-block byte transformer as Complete Babel. It has 108,288 parameters, a 256-byte vocabulary and 128 learned positions. Each FP32 checkpoint carries a weight checksum and a training stage. The quantized model has a complete 108,288-byte `babel-q8-v1` address, with the canonical checksum and tensor order.

[Download the checkpoints, Q8 addresses, training logs and all D–H results](https://raw.githubusercontent.com/Gerafftes/Library-of-Minds/de9eed6e5ababe8afd89422c4581ac68cb1a0ee1/docs/results/phase6-guided-discovery.zip). Open **Research Lab → Reference Lab** and choose a file from `reference/` ending in `.safetensors`. The lab compares raw FP32 and Q8 answers, runs an exploratory validation benchmark and opens or exports the resulting Q8 address. The `.babel` files also open directly in Complete Babel. Arithmetic's `arithmetic-qat` checkpoint and address are the variants trained with simulated Q8 rounding.

## Training

The Rust Benchmark V2 generator creates the training data. Each family has 256 balanced rounds. Character uses 1,024 marked symbol prompts. Copy uses 1,024 two- or three-letter examples. Pattern uses 1,024 continuations of a two-symbol cycle. Arithmetic uses 2,560 tasks asking for the ones digit of a sum. Logic uses 512 evaluations of binary AND, OR and XOR. The short prompt templates and selected answer alphabets are part of the task distribution.

PyTorch uses AdamW with its default betas and weight decay, batch size 48 and learning rate 0.003. Cross-entropy applies to target bytes with teacher forcing. Model initialization uses seed 226, training data seed 6101 and batch draws seed 6301. Each family trained for 1,000 updates. The arithmetic pilot reached 42.8% validation exact. The prespecified final arithmetic recipe used 4,000 updates after reviewing the pilot validation. The pilot log is in `training/pilot.json`.

A validation drop above five percentage points triggered 400 additional QAT steps at learning rate 0.00075 using seed 6302 for batch draws. The forward pass applies ties-to-even rounding and clipping with the existing Q8 scales. The backward pass uses a straight-through estimator. The trigger fired for arithmetic. The independent test plan reserved one QAT Q8 variant per family in advance.

The final run took 36.2 seconds of training on an Apple M4 CPU with one PyTorch thread. This includes 18.7 seconds of arithmetic FP32 training and 2.0 seconds of QAT. The manifest records training examples processed, parameters, package versions, hashes, losses, validation scores and clipping. Arithmetic clipped 3,406 codes during post-training quantization. Character, copy and pattern clipped zero codes. Logic clipped five.

## Experiment D · Architectural capability

These are exact greedy matches using every byte in the vocabulary. Each of validation, interpolation and extrapolation contains 64 fresh rounds. The independent outcomes across all reference states use a planned comparison count of 60. Each task contributes its raw output, target log probability and control scores to the archive. Confidence intervals are 95% round-level Hoeffding intervals.

| Task | Tasks per split | FP32 / Q8 validation | Untrained FP32 interpolation | Trained FP32 / Q8 interpolation | Trained FP32 / Q8 extrapolation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Character | 256 | 100% / 100% | 0.4% | 100% / 100% | 0% / 0% |
| Copy | 256 | 100% / 100% | 0% | 100% / 100% | 0% / 0% |
| Pattern | 256 | 100% / 100% | 0% | 100% / 100% | 0% / 0% |
| Arithmetic | 640 | 84.8% / 72.0% | 0% | 91.1% / 77.8% | 10.0% / 9.8% |
| Logic | 128 | 100% / 100% | 0% | 100% / 100% | 16.4% / 15.6% |

All five trained Q8 addresses passed the corrected control checks on validation and interpolation. Arithmetic QAT Q8 reached 85.2% on validation, 92.0% on interpolation (95% interval 75.1–100%) and 9.8% on extrapolation. Its interpolation gain over the best constant baseline was 82.0 percentage points. The published extrapolation suites combine changes such as unfamiliar symbols, longer cycles, longer operands, new wording and negation. Zero reference variants passed those suites. The compact logic prompts reuse a finite truth table with new contexts. The arithmetic result covers the ones-digit rule within the sampled operand range.

The tests cover 15,744 generated answers. PyTorch and native Rust agreed on every greedy byte. Native logits at 48 recorded prompt positions differed from PyTorch by at most 0.000052. The WASM check replays all 48 positions, verifies trained Q8 file round-trips and checks the Rust-derived Q8 IDs of the FP32 checkpoints. The published checkpoints have gradient-training provenance. Reference-guided runs require a selected trained checkpoint and record its full Q8 root and FP32 checksum.

## Reproduce

From the repository root, use the [pinned Python environment](reference.md#regenerate-test-fixtures), build the local study executable and choose fresh directories. The scripts save the finalist IDs and test design before opening the held-out results. Runs of these published test banks reproduce the published evidence.

```sh
python3 scripts/fetch-archives.py 5-6
cargo build --locked --release --manifest-path crates/mind-engine/Cargo.toml --example guided_study
python tests/reference/train_reference.py crates/mind-engine/target/release/examples/guided_study /tmp/minds6-reference
python tests/reference/evaluate_reference.py crates/mind-engine/target/release/examples/guided_study /tmp/minds6-reference /tmp/minds6-D
python3 tests/check_guided_study.py --extract-reference /tmp/minds6-parity
sh scripts/build-wasm.sh
node tests/wasm-guided-parity.mjs /tmp/minds6-parity
```
