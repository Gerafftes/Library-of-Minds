# Experiment X · frozen MAP-Elites comparison

Audit all 36 historical Random Search and MAP-Elites pairs at 99,984 logical logits. Repeat the historical Full Model comparison at initialization 226 for each task with the original native runner. The new intervention uses the first two Phase 7.3 starts, 226 and 7, on both tasks and all three masks. Each method therefore has twelve paired starts. Use the same Phase 7.3 FP32-seeded, canonically quantized root construction, Architecture-aware newcomers and the same first eight candidates at each start. Separate proposal streams by task and initialization seed. Keep them paired across methods and masks.

## What each candidate pays for

Every arm gets 208 candidates, including the root and warm-up. This matches the earlier 9,984-logit checkpoint by number of evaluated legacy profiles. Charge each candidate 48 logits for the historical profile at seed 7311, 96 for Phase 7.4 Combined Fitness at seed 74101 and eight for position probes. The total is 31,616 logical logits per run. Reuse an identical candidate observation within each start and the immutable trunk inputs inside Output-only. Charge those evaluations in full and record physical calls and cache hits separately.

Retain the original 10×10 atlas, diversity on the horizontal axis and correctly responding counterfactuals on the vertical axis, with the original elite ranking by actual task score, target log probability and canonical ID. Give every method a passive primary atlas. Track its cell counts at 1, 8, 20, 52, 104 and 208 candidates, final elites, QD sum and mean elite quality, occupied-cell union, novelty per budget, parent-child cell changes, and contribution of each operator. Report the two tasks separately and distinguish per-run coverage from pooled coverage.

## Search arms

| Comparison | Frozen policy after warm-up |
| --- | --- |
| Random Search | 100% Architecture-aware newcomers |
| Standard Evolution | Eight best unique parents, uniform parent sampling, 17 weights at signed strength 8 |
| MAP-Elites original | Uniform sampling over occupied primary cells, 17 weights at signed strength 8 |
| MAP-Elites multi-scale | Original parent rule, 60% local 17×8, 30% medium 108×16, 10% jump 5,414×32 |
| MAP-Elites with newcomers | Original mutation, separate 10%, 25% and 50% newcomer rates |
| Standard Evolution multi-scale | Original population rule with the same 60/30/10 mixture |

The newcomer schedule fixes the exact shares over 200 post-warm-up proposals and distributes them throughout the run using a seed-shifted permutation of each 20-proposal cycle. Project newcomers into the frozen mask. Keep the 0% single-scale and 0% multi-scale variants as references and add a multi-scale 25% arm for the joint intervention. Use the same absolute mutation sizes across masks. Record applied signed changes and output changes rather than treating nominal dose as realized.

Run six further MAP-Elites ablations. Change one setting from the original in each arm. The settings are 108 weights at strength 8, 17 weights at strength 32, least-used-cell parent selection, active 20×20 resolution, active Answer Mass × Conditional Accuracy, and Combined Fitness as the active elite rank. Track each arm on the unchanged passive primary atlas.

## Secondary atlas definitions

Re-bin the same candidate streams on 5×5 and 20×20 grids with the original axes. Compare three additional 10×10 atlases. Their axes are output diversity × mean input sensitivity (total variation), Answer Mass × Conditional Accuracy (restricted A/B/C/D argmax) and output diversity × position sensitivity (fraction of eight greedy outputs changed). For position, move the Character Selection symbol before the tag and move the Retrieval query before its record pair. Select two original prompts per target byte, balance record order for retrieval, and retain the same target byte and context length. Use equal-width bins and the historical passive elite rank for all alternate grids. Compare paired method ordering within each grid. Treat an increase in occupied cells from re-binning as a measurement change.

## Evidence and selection

For the count, strength, newcomer, parent, active-grid and quality interventions, a practical coverage effect is a gain of at least one cell in the pooled mean paired difference and a positive lower bound of a 95% paired bootstrap. Bootstrap seeds within each task/mask block with equal block weight. The 50% newcomer arm is the primary exploration intervention. Mark a one-cell gain ruled out for a tested intervention whose upper bound is below one and report the scope of any remaining alternatives.

For the neighbor mechanism, require an original median mutation cell-transition rate of at most 10% and a gain of at least 20 percentage points in the jump operator of the same-cohort multi-scale arm, alongside a median gain of at least ten points in changed output bytes. For feature imbalance, require at least 95% of the independent Random Search sample proposals in the lowest reaction bin on each task. For coarse resolution as an explanation of the original ordering, compare the original pair at 20×20 and test whether the active 20×20 arm changes the passive 10×10 outcome. For quality compatibility, test the two active swaps separately and show the secondary atlases' descriptive outcomes. Assign a supported, refuted or open status to every §29 hypothesis, with the precise scope and evidence.

Freeze one canonical winner per run by highest corrected discovery Combined Fitness, breaking ties by canonical ID, then evaluate it on a fresh public bank. Use seed 74970 with 128 Character Selection tags and seed 74971 with 16 balanced-order Retrieval tags. Report raw exact and Retrieval pair and order-invariant exact together with Combined Fitness. Keep the sealed hold-out panel for Auftrag 11.

Select the overall comparator for Auftrag 11 and the best MAP-Elites variant by mean occupied primary cells across the twelve paired runs. Break ties by mean primary QD sum, then mean best discovery Combined Fitness and finally stable method name. Public validation is used for reporting generalization.
