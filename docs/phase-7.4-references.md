# Phase 7.4 trained retrieval references

## Frozen protocol

Fit Full Training, Frozen Core and Output-only controls on the unchanged 108,288-parameter byte transformer. For each of the six established initialization seeds (226, 7, 73, 733, 7333, 73333), all four arms share the same initial weights and the trained arms share the same minibatches. Untrained retains the seed model. Output-only updates the byte head (16,640 parameters), Frozen Core updates both embedding tensors and the byte head (41,216), and Full Training updates all 108,288 parameters. The three trained arms use FP32 AdamW for 1,000 updates with batch size 64, learning rate 0.003 and the existing Phase 7.1 defaults. The minibatch seed is the initialization seed plus 9000. Use the final checkpoint for every seed.

The training pool contains the corrected 96-row discovery bank plus a separate balanced bank of 256 tags with seed 74001, for 12,384 prompts. Each record assignment appears with both queries in both orders. Validation uses the predeclared seed 74201 and 1,024 unseen tags. Discovery scores are in-sample. Freeze the entire FP32 cohort before scoring any validation predictions. The sealed held-out panel remains reserved for final confirmation. [Benchmark and preflight](phase-7.4-benchmark.md)

Score unrestricted greedy bytes using Pair Exact, Order-invariant Exact and the three reaction metrics. The oracle computes the same answers directly from the prompts and codebook. Report all variant/seed pairs. Quantize each checkpoint once with the canonical Complete Babel codec and re-evaluate the decoded address. Check the FP32 frozen tensor hashes and the corresponding Q8 code slices against the same seed's untrained checkpoint. The full-batch measurements use the existing PyTorch reference runtime. Check native Rust logits and greedy output on two validation groups per checkpoint and precision.

For this development control, call an arm reliable when all six seeds achieve at least 95% order-invariant exact on the unseen-tag validation bank in both FP32 and Q8. This establishes representability and repeatability for this task distribution and training procedure. If no trained arm clears that gate, record retrieval as unachieved and use Character Selection as the primary task in follow-up experiments. The independent all-bank generalization rule remains the one specified in the benchmark protocol.

## Reproduce

Use the [reference Python environment](reference.md#regenerate-test-fixtures). Run from the checkout root and choose a new output directory. Training and assessment are separate commands so the frozen cohort exists on disk before validation.

```sh
cargo build --locked --release --manifest-path engine/Cargo.toml \
  --example retrieval_references --example guided_study
engine=engine/target/release/examples/retrieval_references
parity=engine/target/release/examples/guided_study
output=$(mktemp -d)
python tests/reference/retrieval_references.py train "$engine" "$parity" "$output"
python tests/reference/retrieval_references.py assess "$engine" "$parity" "$output"
```
