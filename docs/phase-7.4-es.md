# Phase 7.4 · verified FP32 evolution strategies

[Frozen verification protocol](phase-7.4-es-plan.md) · [Control inputs and thresholds](results/phase7-4/es-controls/plan.json)

## Control results

All 30 runs passed on the first frozen configuration. Each variant completed the quadratic and linear controls at seeds 226, 7 and 73. The quadratic gate required a final MSE ≤ 0.005 and at most 1% of the starting MSE. The linear gate required at least 98% accuracy and logistic loss ≤ 0.22 on 64 disjoint test points. Values below span the three seeds. Every run used 128 complete populations of 32 evaluations.

| Version | Final quadratic MSE | Linear test accuracy | Worst linear test loss |
| --- | ---: | ---: | ---: |
| `es-basic-v1` | 0.000603–0.001506 | 100% | 7.34e-5 |
| `es-antithetic-v1` | 0 | 100% | 6.47e-5 |
| `es-rank-based-v1` | 0.000616–0.001194 | 100% | 6.58e-5 |
| `es-layer-scaled-v1` | 0.000286–0.001283 | 100% | 6.15e-4 |
| `es-masked-v1` | 0.000603–0.001506 | 100% | 7.34e-5 |

The independent NumPy implementation matched **all 3,840 FP32 control iterations bit for bit** and also matched every candidate in the ten one-step fixtures bit for bit. The coordinate tolerance was 2e-6. The maximum absolute reward error was 8.88e-16, within the fixed 2e-12 tolerance. All five constant-reward variants logged `skipped_zero_spread` and preserved the center bits. The bucketed rank fixture exercises exact ties.

[Per-seed results](results/phase7-4/es-controls/by-seed.csv) · [Numerical verification](results/phase7-4/es-controls/verification.json)

## Implementation and resource checks

`evolution::es::Engine` calls a deterministic, read-only objective on each FP32 proposal. ES-Basic uses population reward z-scores and the `α/N` weighted update from Qiu v3. It reconstructs the directions from the seed ledger and reduces in candidate order. The four local variants have separate version strings. [Qiu et al. v3, Algorithms 1 and 2](https://arxiv.org/html/2509.24372v3#S3)

Each worker writes proposals into one reusable buffer from the unchanged center. After validation and reduction, the engine swaps in the new FP32 center. Failed batches and nonfinite updates preserve the last committed center, iteration and reward ledger. Save the configuration, center and completed iteration count to use `Engine::resume`. The control trace includes those seed and parameter inputs, the evaluated rewards, reports and each new center.

The 108,288-coordinate, 128-candidate check used **1,735,936 bytes** of accounted workspace under the **2 MiB** cap. One byte below the calculated minimum was rejected before candidate allocation. The budget counts the center, reusable worker buffers, scratch reduction and reward storage, and requested native worker stacks. The objective owns its own data and any model or readout cache.

The production masks exposed 108,288 Full Model, 41,216 Frozen Core and 16,640 Output-only coordinates. All frozen coordinates retained their original bits. Rust tests matched an uneven four-worker batch with serial evaluation and matched a resumed run with uninterrupted execution.

## Reproduce

Use the [reference Python environment](reference.md#regenerate-test-fixtures) with NumPy 2.5.5.

```sh
cargo test --locked --release --manifest-path crates/mind-engine/Cargo.toml --lib evolution::es
cargo build --locked --release --manifest-path crates/mind-engine/Cargo.toml --example es_controls
run=$(mktemp -d)
crates/mind-engine/target/release/examples/es_controls > "$run/controls.jsonl"
python tests/reference/es_controls.py "$run/controls.jsonl" "$run/report"
```

The [audit ZIP](https://github.com/Gerafftes/Library-of-Minds/releases/download/phase-7.4/es-audit.zip) contains the frozen plan and the complete native trace. A second native run produced a byte-identical trace. To replay the Python checks without running Rust again, extract the archive and pass its `controls.jsonl` to the verifier. [SHA-256 checksums](results/phase7-4/es-controls/SHA256SUMS)

The simple-control gate for this task is complete. Transformer and Q8-evaluated checks are separate gates in the handoff.
