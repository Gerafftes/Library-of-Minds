# Experiments U and V · frozen transformer ES protocol

## Comparisons and stage order

Use the verified seeded ES update and Combined Fitness on the fixed 96-prompt Character Selection discovery bank. Compare paired runs with the same initial decoded Q8 address, active coordinates, perturbation seeds, population, noise and learning rate. All three modes use FP32 Gaussian directions.

| Mode | Scored proposals | Retained center |
| --- | --- | --- |
| FP32 | Original FP32 proposal | FP32 update |
| Latent FP32/Q8 | Canonically projected Q8 proposal | FP32 update |
| Projected Q8 | Canonically projected Q8 proposal | Canonically projected Q8 update |

Use the unchanged Complete Babel codec for every projection. Evaluate final discovery incumbents in both FP32 and decoded Q8 outside the optimization budget. Compare methods on their Q8 readouts. Keep each mode's own discovery winner and retain the current center's measurements separately.

1. **Output head control.** Freeze the validated Character Selection reference trunk and zero the byte-head matrix and bias. Optimize all 16,640 head coordinates. Pilot on the seed-226 trunk. Main starts use the three trained Q trunks at seeds 226, 7 and 73. The stage cap is 1,041 discovery evaluations in the main run. Report separately whether the FP32 positive control reaches 95% validation raw exact. Check the trained head and frozen-readout parity before escalating an integration failure.
2. **Recovery.** Use the exact eight Experiment T start addresses and its 260-coordinate answer-row mask. The two pilot starts independently replace either the A row or all four answer rows using new layer-specific donors. Cap each main run at 250 discovery evaluations. Use the same public validation seed 74626 and all 512 prompts as T. Reconstruct the original T incumbents at the exact ES costs, and retain the original T curves as well.
3. **Untrained search.** Use architecture-aware Q8 initialization and allow all 108,288 coordinates to vary. Pilot at initialization seed 7333 and confirm at 226, 7 and 73. Cap the main runs at 250 discovery evaluations. Compare with paired Random Search and Standard Evolution on those same roots, discovery fitness and fitted budgets. These baselines use the T proposal policies and Combined ranking with the Full Model mask. They share the root and their first seven architecture-aware newcomers. Standard Evolution retains the best eight unique addresses and uses signed 17×8 mutation. This stage uses only untrained roots.

## Public pilot and budget

Each stage uses its own public development bank (32 tags, seeds 74810, 74820 and 74830). Its nine recipes have a common cap of 136 discovery evaluations. Rank recipes by mean development Q8 raw exact over the three modes and the stage's pilot roots, then mean Q8 Combined Fitness, then smaller population and recipe order. Freeze one recipe per stage before its main runs. Use independent search seeds and separate public validation tags in the main runs. Use seed 74840 for the head control and 74850 for untrained search, with 128 tags each. Held-out remains sealed.

| Recipe | Population | σ | α |
| --- | ---: | ---: | ---: |
| Population 16 | 16 | 0.015625 | 0.0625 |
| Baseline | 32 | 0.015625 | 0.0625 |
| Population 64 | 64 | 0.015625 | 0.0625 |
| Population 128 | 128 | 0.015625 | 0.0625 |
| Lower noise | 32 | 0.00390625 | 0.0625 |
| Higher noise | 32 | 0.046875 | 0.0625 |
| Lower update | 32 | 0.015625 | 0.015625 |
| Higher update | 32 | 0.015625 | 0.25 |
| Sub-code control | 32 | 0.0009765625 | 0.0009765625 |

Charge 96 logits for the start and for every scored proposal or post-update center. Finish complete population-plus-center steps. Stop when the next step would exceed its cap. Report the actual fitted cost and compare methods at that cost. Track validation readouts separately. Discovery incumbents include both proposal and evaluated center models, selected by Combined Fitness and canonical Q8 ID. Record the start, iterations 1, 2, 4, 8, 16 and 32 where reached, and the final iteration.

## Quantization audit

Shadow-project FP32 proposals for measurement while keeping their rewards entirely FP32. Count proposals whose Q8 address matches the current center, repeated addresses within a population and across a run, and the realized FP32 and Q8 changed coordinates. Measure candidate quantization error and clipping per canonical tensor. Report both the declared σ in FP32 and relative to each tensor's Q8 step, plus realized proposal RMS magnitudes.

For each center update, record its raw FP32 change, rounded Q8 change and actual state change. Count proposed changes that keep the old code after rounding, with saturated cases visible separately. Report numerical zero-spread iterations and precision readouts on the same public validation tasks. A projected center has zero residual after installation. These measurements locate effects at the tested doses, masks and budgets.
