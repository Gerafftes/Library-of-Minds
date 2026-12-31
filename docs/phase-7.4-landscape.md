# Experiments R and S · Q8 fitness landscape and mutation scales

[Frozen experiment plan](phase-7.4-landscape-plan.md) · [Combined Fitness decision](phase-7.4-fitness.md)

## Recommended scales for Auftrag 10

Keep **17 × ±8** as the original single-scale comparator. Use **108 × ±16** for intermediate variation and reserve **5,414 × ±32** for occasional jumps. In the fresh Full Model confirmation, these three settings changed the historical atlas cell in 1, 23 and 57 of 72 gradient-free probes respectively. The jump changed a median 70.90% of validation bytes and produced as many accuracy losses as improvements. These are exploration settings to compare under equal budgets.

One fixed pilot mixture is 60% local, 30% intermediate and 10% jump. Those shares are a starting design for the comparison. The observations measure isolated edits. Use the same mixture for the two multi-scale search arms. For comparisons across masks, test equal editable fractions in a separate arm with the counts below. Keep normalized projections as a diagnostic of mutation dose.

## What the rows measure

The landscape is local to each of 18 fixed parents. Each probe starts again from its parent. Discovery fitness uses the selected Combined Fitness objective on 96 Character Selection prompts. Raw performance and functional distance use a fixed 256-prompt public validation slice. Cell changes and input sensitivity use the 48-prompt Phase 7.3 atlas bank. These are descriptive observations about the six cohorts and their prompt banks.

The reproducible measurements retain the parent and child IDs, seeded operations, both sets of greedy bytes, cell IDs and five distances. Parameter distances use signed Q8 differences. Euclidean distance uses the codec's decoded weights. The tensor-standardized RMS uses one code step as the floor for each tensor's parent RMS. Functional distance is the fraction of different greedy validation bytes. The local slices apply two fixed sparse directions on the Q8 lattice and show `Δ Combined` relative to the parent at the origin.

## Local landscapes and screening

The 12 settings generated 288 probes per group. The numerical neutral band is ±1e-10 Combined Fitness. The practical band is ±1e-4. Validation signs count changes in the number of correct bytes.

| Parent group | Discovery improved / degraded / neutral | Practically neutral | Validation raw exact improved / degraded / unchanged (count) |
| --- | ---: | ---: | ---: |
| Untrained | 55.9% / 41.3% / 2.8% | 93.1% | 6 / 24 / 258 |
| Random Search winners | 46.5% / 50.0% / 3.5% | 85.8% | 34 / 0 / 254 |
| Evolution finalists | 47.6% / 49.3% / 3.1% | 39.6% | 66 / 87 / 135 |
| MAP-Elites entrants | 50.3% / 47.6% / 2.1% | 92.0% | 3 / 0 / 285 |
| Trained Frozen Core | 24.0% / 72.2% / 3.8% | 89.6% | 0 / 0 / 288 |
| Full Training | 35.8% / 58.3% / 5.9% | 99.7% | 0 / 0 / 288 |

The six trained parents and all 576 of their screening children scored 100% raw exact on the public Character Selection slice. The historical Random Search and MAP-Elites parents started at 0% on this slice, which sets a floor on measured losses in those groups. Across gradient-free groups, 577 children improved discovery fitness. Of these, 88 improved validation raw exact, 29 degraded it and 460 stayed unchanged.

| Screening setting | Q8 Hamming | Median Q8 L1 | Median decoded L2 | Median standardized tensor RMS | Median changed validation bytes | Validation raw exact ↑ / ↓ / = | Atlas switches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 × 8 | 17 | 76 | 0.0702 | 0.00267 | 1.17% | 3 / 4 / 89 | 4/96 |
| 108 × 16 | 108 | 912 | 0.3531 | 0.02421 | 5.86% | 11 / 14 / 71 | 31/96 |
| 5,414 × 32 | 5,414 | 89,119 | 4.9341 | 0.50518 | 66.21% | 22 / 18 / 56 | 69/96 |

These are the gradient-free screening results for the three settings carried forward. The full size sweep covers 1, 17, 108, 512, 1,024 and 5,414 weights, and the strength sweep covers 1, 4, 8, 16 and 32. At fixed size 108, increasing the strength from 1 to 32 moved the median output distance from 0.78% to 11.33% and cell switches from 5 to 38 of 96. At 5,414 × 32 there were 3,843 clipped requests in 519,744 edits, including 252 reflected steps at a signed boundary. The realized Hamming count stayed 5,414 in each of these ordinary Q8 proposals.

| Screening distance | Pearson with validation Δ raw exact | Spearman with validation Δ raw exact |
| --- | ---: | ---: |
| Hamming | 0.017 | −0.025 |
| Signed-code L1 | 0.035 | −0.030 |
| Decoded L2 | 0.033 | −0.029 |
| Tensor-normalized RMS | 0.027 | −0.028 |
| Greedy-byte functional distance | 0.053 | −0.015 |

The pooled distances describe the magnitude of the disturbance more clearly than the direction of accuracy change. Across the four parameter distances, Spearman correlation with the magnitude of the Combined Fitness change was 0.669–0.719. Correlation with the magnitude of the raw-exact change was 0.233–0.255. The summary records signed and absolute-effect correlations separately for each group.

## Absolute, relative and norm-matched confirmation

Use the fresh six repetitions per parent and setting. The table pools only the 12 gradient-free parents under the Full Model mask. Improvement, loss and equality refer to raw exact on the public validation slice.

| Scale | Raw exact ↑ / ↓ / = | Atlas switches | Median changed validation bytes | Median absolute input-sensitivity Δ |
| --- | ---: | ---: | ---: | ---: |
| 17 × 8 | 6 / 1 / 65 | 1/72 | 1.17% | 0.00010 |
| 108 × 16 | 8 / 7 / 57 | 23/72 | 5.86% | 0.00063 |
| 5,414 × 32 | 13 / 13 / 46 | 57/72 | 70.90% | 0.00915 |

Equal absolute counts use 17, 108 and 5,414 codes at every mask. Equal fractions give 6, 41 and 2,061 editable codes under Frozen Core and 3, 17 and 832 under Output-only. Norm matching targets the realized Full Model dose for the same parent and seed.

| 5,414 × 32 reference scale | Rule | Median realized sites | Median standardized tensor RMS | Atlas switches | Raw exact ↑ / ↓ / = |
| --- | --- | ---: | ---: | ---: | ---: |
| Full Model | Common baseline | 5,414 | 0.50789 | 57/72 | 13 / 13 / 46 |
| Frozen Core | Absolute | 5,414 | 0.33112 | 58/72 | 12 / 14 / 46 |
| Frozen Core | Relative | 2,061 | 0.18967 | 45/72 | 8 / 16 / 48 |
| Frozen Core | Norm-projected | 5,414 | 0.50663 | 60/72 | 10 / 17 / 45 |
| Output-only | Absolute | 5,414 | 0.44810 | 55/72 | 13 / 16 / 43 |
| Output-only | Relative | 832 | 0.16225 | 43/72 | 7 / 13 / 52 |
| Output-only | Norm-projected | 5,414 | 0.50644 | 57/72 | 8 / 20 / 44 |

Norm-projected rows in this table include all attempts. Across all six groups, 599 of 648 matched within ±2%. Ten targets were beyond the maximum reachable norm along their fixed direction. The largest relative miss was 24.72%. At the local scale under Output-only, nearest-even rounding left between 7 and 17 realized changes from the 17 requested. At the jump scale on gradient-free parents, the norm-projected runs clipped 32,448 Frozen Core and 32,451 Output-only requests, roughly 8.3% of the requested sites in each scope.

The paired comparison restricts the normalized analysis to successful matches. At the jump scale it contains 67 gradient-free pairs per restricted mask. The median restricted-to-Full-Model norm ratio rounds to 1.0001 for Frozen Core and 0.9999 for Output-only. Both paired median raw-exact differences are zero. Per-mask distributions and all residuals are in the summary and observations. Two trained Frozen Core parents dropped to 90.63% and 74.61% under matched, large Frozen Core edits. The other 376 trained Frozen Core confirmation probes and all 378 Full Training probes stayed at 100% on this slice.

## Tensor sensitivity

The table gives median public raw-exact changes for the six trained parents, in percentage points. For each scope there are 24 mutations, six zeroings and 24 independent resets.

| Tensor group | 108 × 8 | Zero | Random reset |
| --- | ---: | ---: | ---: |
| Token embeddings | 0 | −75.00 | −75.00 |
| Position embeddings | 0 | −72.27 | −70.31 |
| Attention projections | 0 | −75.00 | −75.00 |
| Feedforward weights | 0 | 0 | −25.00 |
| LayerNorm gains | 0 | −75.00 | 0 |
| Biases | 0 | 0 | 0 |
| Output head | 0 | −100.00 | −100.00 |

Every 108 × 8 tensor-group edit preserved trained raw exact. Combined Fitness still improved in 2 of 24 attention edits and 10 of 24 LayerNorm-gain edits. Interventions on untrained parents had a median raw-exact change of zero in all seven groups, with individual gains and losses. Those parents started at 0–1.56%, so their raw-exact loss was limited by the floor. Reset and zeroing replace whole scopes with different realized distances. The effect sizes describe those operations.

## Figures and audit

The six 7×7 local Q8 slices use disjoint attention and output-head directions. On the evolution finalist slice the sampled changes in Combined range from −0.00885 to +0.00839. On the Full Training slice they range from −9.10e-6 to +2.88e-6 on the same color scale. Each grid is relative to the parent at its marked origin and covers only its two chosen directions.

- [Local fitness distributions](results/phase7-4/landscape/neighborhood-distributions.png)
- [Size and strength sweeps and trained-reference robustness](results/phase7-4/landscape/mutation-scaling.png)
- [Tensor interventions](results/phase7-4/landscape/tensor-sensitivity.png)
- [Local 2D Q8 slices](results/phase7-4/landscape/local-q8-slices.png)

The native run measured 5,424 perturbations across 18 parents, including 1,728 screen rows, 2,268 confirmation rows, 1,134 tensor interventions and 294 slice points. Actual inference used 2,179,200 logical logits, including parent baselines. Twelve identity proposals reused their parent's measurements. The independent Python replay recovered all child IDs and checked signed differences, decoded and standardized distances, greedy metrics, rounding and clipping. The audit ZIP reproduces the summary, CSV and four figures byte for byte. Acceptance point B is met for Experiments R and S. The held-out panel remains sealed. Recovery curves belong to the separate recovery experiments.

[Analysis JSON](results/phase7-4/landscape/summary.json) · [Measurements CSV](results/phase7-4/landscape/observations.csv)

## Reproduce

Use the [reference Python environment](reference.md#regenerate-test-fixtures) with Matplotlib 3.10.8. Start with the original [Phase 7.3 independent archive](https://github.com/Gerafftes/Library-of-Minds/releases/tag/phase-7.3). The preparation script verifies the archive hashes and uses the downloaded Experiment Q archive.

```sh
python3 scripts/fetch-archives.py 7.4
cargo build --locked --release --manifest-path crates/mind-engine/Cargo.toml \
  --example landscape_rs --example fitness_q --example retrieval_references
engine=crates/mind-engine/target/release/examples/landscape_rs
trainer=crates/mind-engine/target/release/examples/fitness_q
converter=crates/mind-engine/target/release/examples/retrieval_references
run=$(mktemp -d)
python tests/reference/landscape_rs.py prepare "$trainer" "$converter" \
  /path/to/phase7-3-independent.zip "$run"
"$engine" screen "$run/cohort.json" 6 > "$run/screen.jsonl"
python tests/reference/landscape_rs.py select "$run"
"$engine" main "$run/cohort.json" "$run/selected.json" 6 > "$run/main.jsonl"
python tests/reference/landscape_rs.py analyze "$run" "$run/report"
```

The [audit ZIP](https://github.com/Gerafftes/Library-of-Minds/releases/download/phase-7.4/landscape-audit.zip) preserves the full parent addresses, the paired Frozen Core checkpoints, the chosen settings and both native logs. To replay the analysis, extract it into a fresh directory and use that directory as the input to `analyze`. [SHA-256 checksums](results/phase7-4/landscape/SHA256SUMS)
