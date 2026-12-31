# Phase 7.4 · Experiment X · MAP-Elites coverage

[Frozen protocol](phase-7.4-atlas-plan.md) · [Phase 7.3 baseline](results/phase7-3/report.md) · [Mutation-scale controls](phase-7.4-landscape.md)

Acceptance E is met. Global exploration and the similarity of locally mutated models explain much of the coverage gap in the tested setup. MAP-Elites with 50% newcomers recovered 2.58 of the 2.92 missing primary cells per run. Random Search kept its lead on the finer 20×20 grid. Random Search is the overall coverage choice for Auftrag 11, and MAP-Elites with 50% newcomers is the strongest MAP-Elites challenger.

## Historical comparison

The Phase 7.3 records give Random Search 36 wins in 36 pairs at 99,984 logical logits. At 9,984 the same 36 pairs give 30 wins and six ties. The native replay repeated Full Model initialization 226 for both tasks and both methods. All eight checkpoint receipts matched occupied cells, QD scores and unique addresses. [Historical pairs](results/phase7-4/atlas-x/historical-pairs.csv)

## Match the test conditions

Experiment X pairs two initialization seeds across three masks and two benchmarks. Within each start the methods share their first eight candidates, distribution, evaluation banks, budget and passive atlas. The legacy 48-row profile keeps the Phase 7.3 axes and ranking. The additional 96-row order-balanced bank and eight paired position probes cost 104 logits per candidate. Each arm evaluates 208 candidates for 31,616 logical logits. The first 208 candidates give a bridge to Phase 7.3's shorter 9,984-logit checkpoint when counting the legacy bank alone.

The multi-scale policy assigns 60% probability to 17 signed edits at strength 8, 30% to 108 edits at strength 16 and 10% to 5,414 edits at strength 32. The 200 post-warm-up slots hold exactly 0, 20, 50, 100 or 200 newcomers depending on the arm. Every candidate counts in full, including duplicate observations and cached readouts. Changes stay inside the corresponding Full Model, Frozen Core or Output-only mask. Candidate allocations, signed deltas, clipped sites, parent and child cells and greedy output differences are traceable in the audit.

The paired interval resamples the two seeds within each task/mask block and weights the six blocks equally. The intervention criterion was a mean gain of at least one primary cell and a paired 95% lower bound above zero. The conclusions describe the tested settings and starts.

## Primary coverage and quality

| Method | Character median cells | Retrieval median cells | Mean cells across paired runs | Mean legacy QD |
| --- | ---: | ---: | ---: | ---: |
| Random Search | 8 | 7 | 7.58 | 0.182 |
| Standard Evolution | 4 | 4.5 | 4.17 | 0.005 |
| Original MAP-Elites | 4 | 5 | 4.67 | 0.005 |
| MAP-Elites multi-scale | 5.5 | 6.5 | 6.00 | 0.090 |
| MAP-Elites with 10% newcomers | 5.5 | 6 | 6.00 | 0.043 |
| MAP-Elites with 25% newcomers | 6.5 | 7 | 6.75 | 0.069 |
| MAP-Elites with 50% newcomers | 7 | 7 | 7.25 | 0.128 |
| Standard Evolution multi-scale | 5 | 6.5 | 6.00 | 0.219 |
| MAP-Elites multi-scale with 25% newcomers | 7 | 7 | 7.08 | 0.184 |

Random Search beat original MAP-Elites in all twelve new pairs. The 50% newcomer arm improved on original MAP-Elites in all twelve and matched Random Search in nine. In the 50% arm, newcomers added 37 post-warm-up cells and the local mutations added three across the twelve runs. The 0%, 10%, 25%, 50% and 100% schedules gave mean coverage of 4.67, 6.00, 6.75, 7.25 and 7.58 cells.

Multi-scale MAP-Elites gained 1.33 cells on average without newcomers, with a paired interval of 1.08 to 1.58. Of its post-warm-up first discoveries, 17 came from 255 jumps, eight from 720 medium edits and zero from 1,425 local edits. The median mutation cell-switch rates within that arm were 1.65%, 15.34% and 76.63% for local, medium and jump mutations. Standard Evolution's mean rose from 4.17 to 6.00 cells with the same mixture.

The pooled Character Selection union reached ten cells with multi-scale MAP-Elites and 25% newcomers, nine with Random Search, and five with original MAP-Elites. On Retrieval those unions were nine, nine and seven. The selection rule uses per-run coverage. The legacy QD sum uses raw exact on Character Selection and pair exact on Retrieval for each cell elite. Standard Evolution multi-scale had the highest mean legacy QD across the tested methods. The best canonical winner in fresh Character Selection validation reached 24.61% raw exact. All fresh Retrieval winners scored zero on pair and order-invariant exact.

![Primary coverage by method and newcomer rate](results/phase7-4/atlas-x/primary-comparison.png)

[Per-run coverage, quality, cost and fresh validation](results/phase7-4/atlas-x/by-run.csv) · [Coverage curves](results/phase7-4/atlas-x/coverage-curves.csv) · [Operator contributions](results/phase7-4/atlas-x/operators.csv)

## Atlas sensitivity

Re-binning the same Random Search and original MAP-Elites candidate streams in the 20×20 passive grid preserved all twelve Random Search wins. The average gap grew from 2.92 to 7.08 cells. The 5×5 grid had seven Random Search wins and five ties. Answer Mass × Conditional Accuracy had eleven wins and one tie. The input-sensitivity and position-sensitivity variants each had twelve wins. These results compare method ordering separately within each definition. Active 20×20 selection changed mean coverage on the frozen 10×10 atlas by −0.17 cells.

![Paired ordering on the alternative passive atlases](results/phase7-4/atlas-x/atlas-sensitivity.png)

[Passive atlas coverage and cell IDs per run](results/phase7-4/atlas-x/passive-atlases.csv) · [Pooled unions and paired intervals](results/phase7-4/atlas-x/summary.json)

## Hypotheses from §29

| Hypothesis | Result in the tested contrast | Evidence |
| --- | --- | --- |
| Too few mutated codes | Refuted at the one-cell threshold | Increasing 17 to 108 edits at strength 8 gained 0.25 cells, with interval 0.00 to 0.50. |
| Too little mutation strength | Refuted at the one-cell threshold | Increasing strength 8 to 32 at 17 edits gained 0.58 cells, with interval 0.33 to 0.83. |
| Too little global exploration | Supported | 50% newcomers gained 2.58 cells, with interval 2.25 to 2.92 and positive differences in all twelve pairs. |
| Unsuitable parent selection | Refuted for least-used-cell sampling at the threshold | Balancing cell usage changed mean coverage by −0.25 cells, with interval −0.58 to +0.08. |
| Coarse atlas resolution | Refuted for the 20×20 test | Random Search still won all twelve re-binned pairs. Active fine selection had interval −0.42 to +0.08 on the primary grid. |
| Highly imbalanced features | Supported | The lowest reaction bin contained 1,199 of 1,200 independent Character Selection draws and 1,194 of 1,200 Retrieval draws. |
| Neighboring models behave too similarly | Supported | Original local mutations switched cells in a median 3.25% of cases. Within multi-scale runs, jumps gained a median 74.34 percentage points in cell switches and 60.42 points in changed output bytes over local edits. |
| Unsuitable combination of features and quality | Refuted for the two active swaps at the threshold | Answer axes changed mean primary coverage by −0.33 cells with interval −0.58 to −0.08. Combined elite ranking changed it by −0.25 with interval −0.58 to +0.08. |

## Selection for Auftrag 11

Use Random Search as the overall comparator under the frozen primary coverage ranking. Retain MAP-Elites with 50% Architecture-aware newcomers after warm-up, uniform sampling of occupied cells and local signed 17×8 edits as the selected MAP-Elites variant. Its mean gap to Random Search was 0.33 cells. The [selection manifest](results/phase7-4/atlas-x/step-11-selection.json) fixes both recipes and points to their canonical public-discovery winners in the audit ZIP.

## Replay

Run from the checkout root with the project Python environment. NumPy and PyTorch support the independent address audit. Matplotlib generates the figures.

```bash
cargo build --locked --release --manifest-path crates/mind-engine/Cargo.toml --example atlas_x
bin=crates/mind-engine/target/release/examples/atlas_x
run=$(mktemp -d)
"$bin" historical "$run" 4
"$bin" run "$run" 8
"$bin" validate "$run" 8
python tests/reference/atlas_x_report.py "$run" "$run/report"
python tests/reference/atlas_x_plots.py "$run/report"
```

The [audit ZIP](https://github.com/Gerafftes/Library-of-Minds/releases/download/phase-7.4/atlas-x-audit.zip) contains the original-replay receipts, all candidate traces, canonical winners and independent public validation predictions. Unpack it in place of a new run for the last two commands. The verification reconstructs all 37,440 candidate Q8 addresses, checks the frozen masks, replays parent and elite selection, and checks the public raw and order-balanced exact scores. Across 180 runs, the engine accounted for 5,690,880 logical discovery logits, 3,229,240 physical Transformer calls, 4,856,856 head readouts, 5,487 profile cache hits and 115,200 independent public validation logits. Native Rust tests and the Phase 7.3 Native/WASM parity check passed. [SHA-256 checksums](results/phase7-4/atlas-x/SHA256SUMS)
