# Phase 7.4 trained retrieval references

## Result

Order-invariant retrieval was unachieved under the frozen protocol. None of the 18 trained checkpoints passed the 95% validation gate in either precision. Character Selection is the primary task for the follow-up experiments. Representability of order-invariant retrieval under other training procedures remains open.

The table gives medians across six seeds on unseen validation tags. Ranges in brackets give the minimum and maximum for order-invariant exact. All values are percentages. Per model and precision, the denominators are 49,152 rows, 24,576 query pairs and 12,288 four-row groups.

| Variant | Raw FP32 | Raw Q8 | Pair FP32 | Pair Q8 | Order-invariant FP32 | Order-invariant Q8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Untrained | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00–0.00] | 0.00 [0.00–0.00] |
| Output-only | 44.68 | 44.30 | 2.77 | 2.81 | 0.71 [0.00–1.26] | 0.61 [0.00–1.18] |
| Frozen Core | 50.01 | 50.00 | 0.53 | 0.21 | 0.00 [0.00–0.00] | 0.00 [0.00–0.00] |
| Full Training | 50.00 | 50.00 | 0.01 | 0.00 | 0.00 [0.00–1.73] | 0.00 [0.00–0.72] |
| Lookup oracle (same prompts, no weights) | 100 | 100 | 100 | 100 | 100 | 100 |

With Full Training at seed 226, 212/12,288 groups were correct in FP32 and 89/12,288 after Q8 conversion. The highest Q8 count across all arms was 145/12,288 (Output-only, seed 226). The training failure was present before quantization. Full Training returned the same byte for both queries in a median 99.97% of FP32 pairs and 100.00% after Q8, which accounts for the gap between single-query and paired scores. [Per-seed counts and IDs](results/phase7-4/references/by-seed.csv)

All 24 canonical addresses round-trip. Frozen FP32 tensors and their corresponding Q8 code slices match each initialization. Native Rust and PyTorch agree on the greedy byte for all 384 validation probes, with a maximum absolute logit difference of `7.153e-6`. The held-out panel remains sealed.

The archive contains all 24 full `model.babel` addresses and 24 FP32 checkpoints, together with the frozen plan, prompt banks, raw predictions, training records and quantization reports. Address files are stored at `<seed>/<variant>/model.babel`. The CSV links each result row to a canonical Q8 ID and file. [Download the reference archive](https://github.com/Gerafftes/Library-of-Minds/releases/download/phase-7.4/retrieval-references.zip) · [Raw summary](results/phase7-4/references/summary.json) · [SHA-256 checksums](results/phase7-4/references/SHA256SUMS)

## Frozen protocol

Fit Full Training, Frozen Core and Output-only controls on the unchanged 108,288-parameter byte transformer. For each of the six established initialization seeds (226, 7, 73, 733, 7333, 73333), all four arms share the same initial weights and the trained arms share the same minibatches. Untrained retains the seed model. Output-only updates the byte head (16,640 parameters), Frozen Core updates both embedding tensors and the byte head (41,216), and Full Training updates all 108,288 parameters. The three trained arms use FP32 AdamW for 1,000 updates with batch size 64, learning rate 0.003 and the existing Phase 7.1 defaults. The minibatch seed is the initialization seed plus 9000. Use the final checkpoint for every seed.

The training pool contains the corrected 96-row discovery bank plus a separate balanced bank of 256 tags with seed 74001, for 12,384 prompts. Each record assignment appears with both queries in both orders. Validation uses the predeclared seed 74201 and 1,024 unseen tags. Discovery scores are in-sample. Freeze the entire FP32 cohort before scoring any validation predictions. The sealed held-out panel remains reserved for final confirmation. [Benchmark and preflight](phase-7.4-benchmark.md)

Score unrestricted greedy bytes using Pair Exact, Order-invariant Exact and the three reaction metrics. The oracle computes the same answers directly from the prompts and codebook. Report all variant/seed pairs. Quantize each checkpoint once with the canonical Complete Babel codec and re-evaluate the decoded address. Check the FP32 frozen tensor hashes and the corresponding Q8 code slices against the same seed's untrained checkpoint. The batched measurements use the existing PyTorch reference runtime. Check native Rust logits and greedy output on two validation groups per checkpoint and precision.

For this development control, call an arm reliable when all six seeds achieve at least 95% order-invariant exact on the unseen-tag validation bank in both FP32 and Q8. This establishes representability and repeatability for this task distribution and training procedure. If no trained arm clears that gate, record retrieval as unachieved and use Character Selection as the primary task in follow-up experiments. The independent all-bank generalization rule remains the one specified in the benchmark protocol.

## Reproduce

Use the [reference Python environment](reference.md#regenerate-test-fixtures). Run from the checkout root and choose a new output directory. Training and assessment are separate commands so the frozen cohort exists on disk before validation.

```sh
cargo build --locked --release --manifest-path crates/mind-engine/Cargo.toml \
  --example retrieval_references --example guided_study
engine=crates/mind-engine/target/release/examples/retrieval_references
parity=crates/mind-engine/target/release/examples/guided_study
output=$(mktemp -d)
python tests/reference/retrieval_references.py train "$engine" "$parity" "$output"
python tests/reference/retrieval_references.py assess "$engine" "$parity" "$output"
```
