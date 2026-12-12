# Experiment Y · frozen final comparison and confirmation

Compare eight pilot-supported methods from untrained Q8 starts. The Character Selection and order-balanced Retrieval discovery banks use seed 74101. Use all combinations of the three predeclared masks and initialization seeds 226, 7, 73, 733, 7333 and 73333 at both budget tiers. Every method at a given task and seed starts at the same canonical conversion of the untrained FP32 seed model. Freeze the two blocks and final normalization for Frozen Core. Freeze the entire trunk for Output-only.

| Method | Frozen recipe |
| --- | --- |
| Random Search | Architecture-aware newcomers projected into the current mask |
| Standard Evolution | Eight best unique parents, uniform selection, 17 signed edits at strength 8 |
| Multi-scale Evolution | The same eight-parent rule with probabilities 60% for 17×8, 30% for 108×16 and 10% for 5,414×32 |
| Original MAP-Elites | Uniform occupied-cell selection on the historical 10×10 atlas, 17×8 |
| Improved MAP-Elites | Original MAP-Elites and Experiment X's 50% Architecture-aware newcomer schedule |
| FP32 ES | FP32 center and native FP32 discovery rewards, with canonical Q8 exports |
| Latent FP32/Q8 ES | FP32 center and canonical Q8 discovery rewards |
| Projected Q8 ES | Canonical Q8 discovery rewards and projected center |

Use the three untrained-start U/V ES configurations with population 32, σ = 0.015625 and α = 0.25. Legacy methods share the root and seven newcomers. Use the original elite and population rankings from Experiment X. Use the fixed X sampling and multi-scale streams with new search seeds starting at 91000 plus 16 times the initialization seed and the task index. ES uses a separately offset seed shared by its three modes. Experiment W's low-dimensional bases failed the pilot improvement criterion. Keep its results descriptive and leave its Y contrast slot vacant.

## Fit the budgets

Every candidate pays for 96 logits on the corrected discovery bank and 48 logits on the Phase 7.3 profile bank. The historical 10×10 atlas remains passive for comparisons and is active only in the two MAP-Elites methods. Compute its descriptors on canonical Q8 in every arm. Optimize using Combined Fitness in ES. Use native FP32 rewards only in FP32 ES. The other methods retain their pilot parent policies and select exported incumbents by the corrected discovery Combined score, with canonical ID as the tie-break.

Reserve 3,072 independent public validation logits at each of two milestones, using prefix tags from seed 74201 (768 Character Selection tags or 64 Retrieval tags). Use corrected native Q8 scoring on all the exported incumbents. Keep validation outside the search feedback and include its cost in the budget. The main tier uses 661 candidates and one validation checkpoint for 98,256 total logits. The extended tier reaches 1,618 candidates and includes both validation checkpoints for 239,136 total logits. The counts fit complete ES batches of 32 perturbations and one scored center. Record logical and physical calls, head readouts, prompt bytes, unique addresses, cache reuse, actual prefix token steps, proposal cost, update cost, active wall time and memory. Run bit-parity and resource pilots on the public data. A million-logit tier is outside the frozen comparison.

Summarize every individual run and report median, minimum, maximum, sample standard deviation and paired mean differences with descriptive 95% resampling intervals at each tier. Apply the benchmark protocol's strict practical margins to the six paired roots. The 17-of-18 rule reserves an independent confirmatory method family. Report the six-root contrasts descriptively. For validation-to-target comparisons use the same one-sided multiplicity correction with the actual public tag count and include every validation call through the first qualifying checkpoint. Preserve censoring for arms that miss. Recovery comparisons use the separately labeled U/T results at their exact common cost.

## Freeze one deck before opening any held-out bank

Select one canonical finalist for each task, method and mask from the six main-tier incumbents. Rank by public primary accuracy, public Combined Fitness and canonical ID. Commit their complete canonical addresses and the immutable manifest before first private key access. Per task also freeze the seed-226 trained controls for each training scope and the common untrained root. For Character Selection use the historical archived Output-only and Frozen Core controls and the corrected full reference. For Retrieval use the three order-balanced training controls. Keep the four controls separate from the untrained search cohort.

Bind the manifest to this plan, the benchmark protocol, the executable digest, the original bank commitments and the selected address digests. Record exposure before scoring. Regenerate the 14 committed banks inside the native assessor, verify their hashes and keep the custody key and plaintext prompts outside the result artifacts. Use all seven 1,024-tag conditions and the unchanged 414-test family with the existing preflight lower bound. Keep duplicate and unused slots in the correction. Report every bank and apply the all-seven rule to each finalist. Use no held-out outcomes in selection. Any later revision uses fresh confirmation data.
