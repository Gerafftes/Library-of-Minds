# Experiment T · frozen reverse-search and recovery protocol

## Validated starting model

Use the Q8 Full Training Character Selection reference at seed 226 from Experiment Q. Its canonical ID is `cc18006de9f235626fb0d398284fb68d57bbe18cec005b3d598e631c4aa3e0d6`. Check the full address and reproduce 100% raw exact on the 1,024 public validation tags at seed 74201. The retention threshold is 95% raw exact in the familiar layout. The 25% chance baseline is reported separately. Use the fixed first 64 public validation tags (256 prompts) for the damage curves and start enrollment. The reserved Phase 7.4 held-out panel remains sealed.

## Dose and damage mechanisms

Test 0.001%, 0.01%, 0.1%, 1%, 5%, 10%, 25%, 50% and 100% of the 108,288 codes. Convert each percentage to the nearest count, with at least one edit. Use eight independent replicates. The signed Q8 operator draws a direction and uniformly samples step magnitude from 1 through 32 at each selected coordinate. Count realized changed codes and distances after clipping and reflection.

- **Independent signed edits.** Draw new coordinates and steps at each dose from the original model. Use seed `760000 + 100 × replicate + stage`.
- **Cumulative chains.** Draw one independent full signed direction at seed `761000 + replicate`. Rank coordinates by SHA-256 of the little-endian 64-bit seed followed by the little-endian 64-bit coordinate. Break hash ties by index. Apply successively longer prefixes of that direction to the previous model. Each coordinate is visited once, so all stages reach their specified realized dose. The nested observations within one chain are paired.
- **Random reinitialization.** Replace 100% of the selected tensor scope from an independent layer-specific Q8 donor. Test the seven R/S scopes and the full model. Use seed `762000 + 100 × scope_index + replicate`. The realized number of different codes can be lower than the number replaced. Report this intervention separately from the 100% signed edit.

Report median and interquartile range by dose, the first observed level below 95% for each replicate, and whether a level at or below 25% occurs. The two dose curves measure local robustness under these operations.

## Saved recovery starts

Keep the 260-coordinate support fixed for every search. It is the four answer rows `A`–`D` of the byte-head matrix and their four biases. The rest of the damaged model is frozen. A moderate candidate replaces one answer row and its bias from a layer-specific donor. Try the 16 donors in order at seeds `763000 + slot`, choosing row `A + slot % 4`. Enroll the first four candidates in the inclusive 50–90% validation range. A severe candidate replaces all four answer rows and biases. Enroll the first four candidates at or below 37.5% among the 16 donors at seeds `764000 + slot`. If a bracket is underfilled, keep drawing in order, up to 64 per severity, under the same gate. Freeze all eight full addresses before any search. Preserve the reference ID, donor recipe, mask indices and starting metrics for Auftrag 8.

## Recovery comparison

Use Random Search, Hill Climbing, Standard Evolution and MAP-Elites. Every run starts from the same damaged address for its trial and uses the same fixed mask. The native search receives only that damaged address and support. Its fitness comes from Combined Fitness on the 96 Character Selection discovery prompts. The original weights are used to generate damage and measure loss. The search objective and proposals use the damaged model and task observations.

Charge 96 logical logits for each complete candidate, including the damaged baseline and seven shared projected architecture-aware newcomers. Use 250 candidates (24,000 optimization logits) per method and start. Pair methods on the search seed `765000 + enrolled_index`. From candidate nine, Random Search continues drawing projected architecture-aware proposals. Hill Climbing mutates its best candidate. Standard Evolution keeps the best eight unique addresses and samples them uniformly. MAP-Elites samples occupied cells uniformly, retaining the best in each cell. The 10×10 atlas uses the original normalized greedy-byte entropy axis and correct reaction rate on the current discovery prompts. It is passive in the other arms and requires no extra logits. The three mutation methods use 17 distinct signed edits of strength 8. Combined Fitness ranks candidates with canonical ID as the final tie-break.

Persist discovery incumbents at candidates 1, 8, 10, 26, 52, 104, 160 and 250. Evaluate those addresses after the search on 128 public validation tags from seed 74626. These tags belong to neither the discovery bank nor the damage enrollment slice. Report raw exact and recovered fraction `(validation score − damaged score) / (reference score − damaged score)`. Full recovery is at least 95% raw exact on this readout. Log validation calls separately from the 24,000 optimization logits. Curves and per-start results are descriptive with four starts per severity. Evolution Strategies is reserved for the subsequent control experiments. This study measures recovery from trained provenance.
