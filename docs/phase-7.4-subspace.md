# Phase 7.4 · Experiment W · Representations and subspace search

[Frozen experiment plan](phase-7.4-subspace-plan.md) · [Q8 fitness controls](phase-7.4-fitness.md) · [Transformer ES controls](phase-7.4-es-transformer.md)

Acceptance D is met. A trained linear readout extracted useful Character Selection signal from the hidden states of untrained transformers. With 32 of 64 principal components, the median was 56.1% on new tags and 43.0% when the answer-bearing symbol moved. In parameter space, the full-space ES arm reached 25% and all eight reduced configurations had medians between 22.8% and 25% at the same budget.

## Activation space

The diagnostic Rust API exposes the token embedding, position embedding, their sum, the output of each block and the input to the byte head for each causal token. The production arithmetic is the existing inference implementation. Reapplying the original byte head to the captured states matched 4,980,736 normal logit values bit for bit across 16 Q8 models. The unit test covers both FP32 and Q8, including full-length and reused contexts.

Fit PCA, random orthogonal projections and highest-variance neuron selections on the 96 discovery rows. Fit the labelled four-class ridge readout on those same rows and evaluate it on 512 new-tag prompts and 128 position probes. Diagnostic accuracy uses four allowed answer classes. The original byte head emits any of the 256 bytes. Both figures use 25% as the accuracy of a constant A/B/C/D answer.

| Model cohort | Models | Median pre-head effective rank | Diagnostic accuracy with 16 PCs | Diagnostic accuracy with 32 PCs | Diagnostic accuracy with 32 PCs, shifted position |
| --- | ---: | ---: | ---: | ---: | ---: |
| Untrained | 3 | 9.75 | 51.4% | 56.1% | 43.0% |
| Historical Output-only | 2 | 9.71 | 53.9% | 51.4% | 47.7% |
| Historical Frozen Core | 2 | 9.33 | 89.1% | 93.1% | 95.7% |
| Fully trained Character Selection | 3 | 3.01 | 100% | 100% | 25.0% |
| Archived evolutionary winners | 3 | 9.07 | 47.1% | 48.8% | 34.4% |
| Untrained-start Projected Q8 ES incumbents | 3 | 9.42 | 39.8% | 35.7% | 27.3% |

The first three taps were constant across discovery at the last causal position, where the final byte and its position are fixed. For the untrained cohort at the pre-head tap, 8 PCs captured 88.4% of discovery variance and gave 34.2% median new-tag diagnostic accuracy. At 32 dimensions PCA gave 56.1%, random orthogonal projections gave 53.7%, and selecting individual high-variance neurons gave 49.8%. The 64-dimensional diagnostic reached 56.6%. The native heads' new-tag median was 0%.

The two matched Frozen Core and Output-only controls have identical transformer blocks and final normalization. Their Q8 embeddings differ at 8,500 and 8,510 coordinates. At 8 PCs, the median diagnostic new-tag result rose from 39.4% with Output-only to 94.3% with Frozen Core. This measures the effect of changed input embeddings on features passed through the same trunk.

The intervention study scored 560 model-and-edit combinations with the original native byte head. In the fully trained cohort, keeping two PCs preserved 100% median exact match. Removing the first four PCs put the median at 25% and changed 75% of generated answer bytes. Removing the four highest-variance individual neurons preserved 100% and changed 0% of answer bytes. This comparison supports a distributed contribution for the measured directions. The original fully trained head's median on the public position probe was 25.8%, with the new-tag median at 100%.

![Activation readouts and interventions](results/phase7-4/subspace-w/activation-probes.png)

[Six-tap spectra, effective ranks and class scatter](results/phase7-4/subspace-w/activation-spectrum.csv) · [Labelled diagnostic readouts](results/phase7-4/subspace-w/activation-readouts.csv) · [Original-head measurements](results/phase7-4/subspace-w/activation-native-head.csv) · [All interventions](results/phase7-4/subspace-w/activation-interventions.csv)

## Parameter space

The optimization variable is the coefficient vector `z` in `θ = θ₀ + Bz`. Each arm starts at the same architecture-aware root for its seed and scores canonical Q8 projections. The reduced bases use disjoint, unit-norm columns. The random basis fills them with seeded signs. The Discovery-fitted basis weights the same coordinate groups using the local update measured by one paid scouting population. Both use a fixed basis for all six optimization steps. The full-space arm uses direct coordinate updates. Selection uses the same Combined Fitness and canonical ID tie-break in every arm.

| Space dimension | Random basis Q8 raw exact | Discovery-fitted Q8 raw exact | Random mean Combined difference | Discovery-fitted mean Combined difference |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 22.75% | 24.90% | −5.58 points | −5.00 points |
| 64 | 25.00% | 25.00% | −1.71 points | −3.64 points |
| 256 | 25.00% | 25.00% | −0.16 points | −1.23 points |
| 1,024 | 25.00% | 25.00% | −1.11 points | −1.56 points |
| Full (108,288) | 25.00% | 25.00% | Reference | Reference |

Raw exact values are medians over six paired starts. The full arm's six scores were all 25.00%. Every reduced export also scored at most 25.00%. The closest reduced result on mean Combined Fitness was the random 256-dimensional basis, with a paired difference of −0.16 points and a 95% bootstrap interval of −2.59 to +1.53 points. Both 16-dimensional arms had lower mean exact accuracy than the full arm. The findings apply to these two basis designs, the tested neighborhoods and the fixed budget.

Each arm used 232 discovery evaluations, or 22,272 logical logits. Of those evaluations, 34 were charged for shared scouting. The 54 arms account for 1,202,688 logical discovery logits, 1,046,016 actual discovery transformer calls with shared scouting, and 27,648 public validation logits. The equal-RMS coefficient scaling is in continuous weight space. After quantization the mean proposal changes relative to the root ranged from about 98,040 to 98,662 codes for Discovery-fitted bases, versus about 105,111 for full space. The maximum measured ES workspace was 1,733,632 bytes. The paired intervals enumerate all resamples of the six start-level differences.

![Parameter search at matched budgets](results/phase7-4/subspace-w/parameter-search.png)

[Per-start Q8 results and costs](results/phase7-4/subspace-w/parameter-by-seed.csv) · [Discovery curves](results/phase7-4/subspace-w/parameter-discovery-curves.csv) · [Paired summary and intervals](results/phase7-4/subspace-w/parameter-summary.json)

## Reproduce and inspect the exports

Use the project Python environment with NumPy and PyTorch. The plots also use Matplotlib. The archive stores the feature captures, public prompts, scouting drafts, coefficient vectors, trace scores and 54 canonical `.babel` files in `search/`. The parameter audit independently rebuilds each basis in NumPy, expands each winning model, applies Q8 rounding and compares the complete saved address. A second native run at seed 226 reproduced the score traces, coefficient files and Q8 exports for all nine arms. The activation and parameter reports regenerate from the unpacked archive. The native and WebAssembly parity tests passed.

```bash
python3 scripts/fetch-archives.py 7.4
cargo build --locked --release --manifest-path crates/mind-engine/Cargo.toml --example subspace_w
bin=crates/mind-engine/target/release/examples/subspace_w
run=$(mktemp -d)
python tests/reference/subspace_w_activations.py prepare "$run"
python tests/reference/subspace_w_activations.py capture "$bin" "$run"
"$bin" search "$run" 8
"$bin" validate "$run" 8
python tests/reference/subspace_w_activations.py analyze "$bin" "$run" "$run/report"
python tests/reference/subspace_w_parameters.py "$run" "$run/report"
python tests/reference/subspace_w_plots.py "$run/report"
```

[Audit ZIP and exported Q8 models](https://github.com/Gerafftes/Library-of-Minds/releases/download/phase-7.4/subspace-w-audit.zip) · [SHA-256 checksums](results/phase7-4/subspace-w/SHA256SUMS)
