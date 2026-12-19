# Experiments R and S · frozen landscape protocol

## Cohort and measurements

Use three parents per group. Take the architecture-aware untrained models at seeds 226, 7 and 73, the three archived Phase 7.3 Character Selection Random Search winners, the three Phase 7.2 Character Selection absolute evolution finalists (Full Model, Frozen Core and Output-only) and the three Phase 7.3 Character Selection MAP-Elites entrants. Use all three Full Training Character Selection anchors from Q. Fit the three paired Frozen Core anchors using the same seeds, data and 600-update schedule as those Full Training anchors. Quantize with the canonical codec and verify that the frozen codes match the corresponding quantized initialization. Freeze the cohort with complete addresses before scoring. [Experiment Q](phase-7.4-fitness.md)

Each child starts from its original parent. Score the 96 Character Selection discovery prompts with Combined Fitness and the first 64 tags (256 prompts) of the fixed public validation bank. Record both changes in Combined and in raw exact. Also measure each child and parent on the original Phase 7.3 Character Selection atlas bank (seed 7311, 12 tags, 48 prompts) with its unchanged 10×10 bins. Record cell changes and the change in mean input sensitivity (total variation across that bank's paired prompts). This uses the historical atlas directly. Held-out data are reserved.

The five distances are the count of changed Q8 coordinates, the sum of absolute signed Q8 code differences, the Euclidean norm of the decoded weight difference, the tensor-normalized RMS below, and the fraction of different greedy bytes on the public validation slice. Keep discovery output flips separately.

For each tensor `t`, divide weight differences by the parent's tensor RMS with a floor of one canonical Q8 step for that tensor. Aggregate the standardized differences as `sqrt(sum((Δw / max(RMS_parent,t, step_t))²) / 108288)`. Including all coordinates in the denominator keeps the norm comparable across masks. Use realized codes after rounding and clipping.

## Screen and confirm

Screen two intersecting sweeps and two boundary cases. Use sizes 1, 17, 108, 512, 1,024 and 5,414 at strength 8. Use strengths 1, 4, 8, 16 and 32 at size 108. Add (1, 1) and (5,414, 32). Strength is the maximum absolute signed step, drawn uniformly from magnitude 1 through that cap. Use eight draws per parent and pair of settings.

Carry the historical 17×8 control into confirmation. Select one intermediate setting from 108×4, 108×8, 108×16 and 512×8. Rank them on the 12 untrained or historically searched parents by the fraction of improved validation raw exact, then fewer decreases, then more atlas changes, then smaller size and strength. Select one jump from 1,024×8, 5,414×8 and 5,414×32 by more atlas changes, then the same improvement and loss criteria, then smaller size and strength. Keep results from the fresh confirmation draws separate.

For each selected setting and parent, draw six matched repetitions with Full Model, Frozen Core and Output-only masks. Compare equal absolute counts, equal fractions of eligible codes (round the full-model fraction to the nearest count), and equal normalized change. The latter uses the same sparse direction and absolute support as the corresponding absolute edit. Rescale its realized signed steps by one nonnegative gain to match the Full Model edit's tensor-normalized RMS, using nearest-even rounding and clipping on the Q8 lattice. Choose the closest realized norm along that direction, favoring a smaller gain on a tie. Record the target, gain, signed relative residual, rounding, saturation and loss of edited sites. A realized match means within 2%. Report misses explicitly. The single Full Model row is the common baseline for all three comparisons.

## Tensor interventions and slices

Use the existing seven sensitivity scopes: token embeddings, position embeddings, attention projections, feedforward weights, LayerNorm gains, biases and output head. The output head contains its bias, which also appears in the Biases scope. Use 108 edits of strength 8 for four independent mutations per parent and scope. Also measure one deterministic zeroing and four independent reinstantiations of that scope from the layer-specific random prior. This prior randomizes biases and normalization gains as well as matrices. Record the actual distance for each operation. Check that bytes outside the selected scope stay fixed.

For the first parent in each group, use two fixed disjoint signed 512×8 directions. Sample one in attention matrices and one in the output head. Evaluate the 7×7 grid of integer coefficients from −3 to +3, clipping to valid signed Q8 codes. These are local Q8 parameter slices. Plot signed score changes relative to each grid's origin.

Use seeds `75000000 + 100000 × parent_index + stage_offset + 100 × setting_index + repeat`, with zero-based indices. The offsets are 0 for screen, 10000 for confirmation, 20000 for tensor interventions and 30000 for slices. Tensor resets add 50 to the corresponding mutation seed. The two slice axes use repeats 0 and 1. The audit rows preserve the seed, parent, operation, scope and realized metrics.

## Reporting

Classify changes in Combined with a numerical neutral band of ±1e-10. Also report practical neutrality inside ±1e-4 and raw-exact signs separately. Report improvements, losses and neutral cases by parent group, screen scale, confirmation regime and tensor intervention. Summarize parent-relative distributions and Pearson and Spearman relationships between each distance and both Combined and raw-exact changes. Interpret these as descriptive results on the chosen parents and prompts. Plot a trained-reference robustness curve from independent disturbances. Recommendations for Auftrag 10 use the fresh screen-selected confirmation results and retain 17×8 as the comparator.
