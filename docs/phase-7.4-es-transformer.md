# Phase 7.4 · Transformer ES and Q8 effects

[Frozen U/V protocol](phase-7.4-es-transformer-plan.md) · [Experiment T](phase-7.4-recovery.md) · [FP32 engine verification](phase-7.4-es.md)

Acceptance C is met on the Character Selection benchmark. With the pilot-selected doses, Q8 scoring and projection preserved final exact-match performance in the output-head control and the untrained runs. Projected Q8 matched the best median recovery on the severe starts. At the smallest tested dose, projection erased every proposed center change in the output-head and recovery pilots. These measurements cover three untrained starts and four archived recovery starts per severity.

## Paired performance

| Method | Frozen head median (3 trunks) | Moderate recovery median (4) | Severe recovery median (4) | Untrained median (3) |
| --- | ---: | ---: | ---: | ---: |
| FP32 ES | 100% | 100% | 75% | 25% |
| Latent FP32/Q8 ES | 100% | 100% | 75% | 25% |
| Projected Q8 ES | 100% | 100% | 87.5% | 25% |
| Random Search | — | 75% | 87.5% | 23.44% |
| Hill Climbing | — | 100% | 75% | — |
| Standard Evolution | — | 100% | 62.5% | 0% |
| MAP-Elites | — | 75% | 50% | — |

Values are public validation raw exact for the final discovery incumbent after canonical Q8 conversion. The modes use paired starts, masks, seeds and discovery budgets. They differ in when they use Q8. FP32 uses continuous candidate scoring and updates. Latent FP32/Q8 scores canonical Q8 candidates and accumulates the update in FP32. Projected Q8 also quantizes the updated center and discards its FP32 residual.

- **Frozen output head.** All three modes reached 100% on trunks 7 and 73 and 50% on trunk 226. The FP32 control passed the 95% gate on two of three starts. Each run used 1,024 evaluations of the 96-prompt discovery bank (98,304 logits).
- **Recovery.** All ES modes brought all four moderate starts from 75% to 100% by the first checked post-update point at 34 evaluations. Hill Climbing first recorded a 100% median at 67 evaluations and Standard Evolution at 232. From the severe starts' 12.5% median, Projected Q8 and Random Search reached 87.5% and recovered two starts each to at least 95%. Random Search had the higher severe median at the intermediate checkpoints through 133 evaluations. The matched final cost was 232 evaluations (22,272 logits).
- **Untrained search.** All nine ES runs ended at exactly 25%, the raw exact accuracy of a constant answer on the balanced A/B/C/D bank. ES beat both paid baselines on this metric at 232 evaluations per run. These runs give no evidence of Character Selection above that accuracy. Recovery uses previously trained weights throughout.

The public pilot screened populations 16, 32, 64 and 128 and nine recipes overall. The pooled development ranking selected population 32 for every stage. It selected σ = 0.046875 and α = 0.0625 for the head, and σ = 0.015625 and α = 0.25 for Recovery and untrained search. The 108 pilot runs used independent development tags and a cap of 136 evaluations. Main validation used 512 prompts per stage, with the original Experiment T bank for Recovery. Validation is accounted for separately from optimization. The held-out commitment is unchanged and the bank remains sealed.

## Recovery at equal cost

![Recovery curves for three ES modes and the four Experiment T methods](results/phase7-4/es-transformer/recovery-overlay.png)

Solid curves show ES and dashed curves show replayed Experiment T incumbents. Coincident curves share points. The dotted line marks the 95% recovery gate. The replay reconstructed every candidate address from the 32 archived Experiment T traces and used their recorded discovery scores to find incumbents at 1, 34, 67, 133 and 232 evaluations. Those 160 incumbents were scored on the same public bank as ES. The exact-cost curves and the original T checkpoints through 250 evaluations are both in the [per-start readouts](results/phase7-4/es-transformer/curves.csv).

## What quantization changed

| Main stage | Declared σ in Q8 steps | Q8 coordinates changed per proposal | Proposal quantization RMSE | Proposed FP32 edits lost to rounding |
| --- | ---: | ---: | ---: | ---: |
| Frozen output head | 12 | 16,086–16,087 of 16,640 | 0.00113 | 13.93–13.99% |
| Recovery | 4 | 233.9 of 260 | 0.00121–0.00258 | 3.43–3.58% |
| Untrained search | 1–16 by tensor | 96,708–98,114 of 108,288 | 0.00208–0.01037 | 2.93–2.97% |

Ranges span the three modes and use editable coordinates. A proposal is unchanged when its canonical address equals the current center's canonical address. A repeat is an address already proposed earlier in the population or run. Both rates were zero in the main runs, and every main center moved to a different Q8 address at every iteration. Clipping is tracked separately. In untrained search it affected up to 2.79% of proposal coordinates overall and 12.40% in the position embedding for FP32 ES.

In the small-dose pilot (σ = α = 0.0009765625, a quarter of one head Q8 step), all 66,560 proposed head edits and all 2,080 proposed Recovery edits in Projected Q8 rounded back to their previous codes. FP32 and Latent FP32/Q8 retained all of their FP32 edits at that dose. Their Q8 centers also stayed fixed over these four updates per start. In the corresponding full-model pilot, Projected Q8 kept 437 of 433,145 proposed FP32 edits. Tensors have different code steps, which is why the full model can still move at the same absolute dose.

Final incumbent raw exact agreed in FP32 and Q8 on every main run. The maximum absolute Combined Fitness gap was 0.00066 for the head, 0.00061 for Recovery and 0.01402 for untrained search. A projected center has zero quantization residual. The paired incumbent readout can still differ because it includes the FP32 proposal before projection.

The [per-tensor measurements](results/phase7-4/es-transformer/tensor-quantization.csv) include declared σ and realized noise in both FP32 and Q8 units, actual changed coordinates, clipping, rounding losses and center-update magnitude. The [machine-readable summary](results/phase7-4/es-transformer/summary.json) includes unchanged and repeat rates, zero-spread counts, center moves and dual-precision gaps. The audit ZIP retains all per-iteration traces and the final FP32 and Q8 model states. The maximum per-optimizer workspace was 1,733,688 bytes against a 2 MiB bound.

## Replay

Use the project Python environment with NumPy and PyTorch. The figure script also needs Matplotlib.

```bash
python3 scripts/fetch-archives.py 7.4
run=$(mktemp -d)
cargo build --locked --release --manifest-path crates/mind-engine/Cargo.toml --example es_transformer
bin=crates/mind-engine/target/release/examples/es_transformer
python tests/reference/es_transformer.py prepare "$run"
for stage in head recovery untrained; do
  "$bin" pilot "$stage" "$run" 6 > "$run/pilot-$stage.jsonl"
  python tests/reference/es_transformer.py select "$run" "$stage"
  "$bin" main "$stage" "$run" 6 > "$run/main-$stage.jsonl"
done
python tests/reference/es_transformer.py match-t "$run"
"$bin" match-recovery "$run" > "$run/matched-recovery.jsonl"
"$bin" baseline "$run" 6 > "$run/baselines-untrained.jsonl"
python tests/reference/es_transformer_report.py "$run" "$run/report"
python tests/reference/es_transformer_plots.py "$run/report/summary.json" "$run/report/recovery-overlay.png"
```

The second native run reproduced all 42 main traces and 168 saved model files byte for byte after ordering the traces by line. NumPy independently re-encoded all saved FP32 states to their recorded canonical addresses and checked the frozen coordinates. The [audit ZIP](https://github.com/Gerafftes/Library-of-Minds/releases/download/phase-7.4/es-transformer-audit.zip) can be unpacked in place of a new run for the last two commands. Its provenance file identifies the exact native commits.

[SHA-256 checksums](results/phase7-4/es-transformer/SHA256SUMS)
