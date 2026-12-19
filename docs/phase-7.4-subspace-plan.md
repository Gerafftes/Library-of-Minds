# Experiment W · frozen activation and parameter protocol

The activation experiment asks what a small linear readout can extract and what the existing byte head uses. The parameter experiment asks whether an affine search space improves canonical Q8 Character Selection at equal discovery cost. Both use the public 96-prompt discovery bank at seed 74101 and freeze all fitting choices before evaluating public validation. The sealed panel is reserved for final confirmation.

## Activation space

Measure the token embedding, position embedding, their sum, the output of each transformer block and the input to the byte head after final layer normalization. Export all six taps for every position through the diagnostic API. Analyze the last causal position for each prompt, where the model emits the answer. The base validation bank uses seed 74940 and 128 tags (512 prompts). The separate position probe uses the first 32 public tags at seed 74941 and moves the answer-bearing symbol next to the start of the context.

| Canonical Q8 cohort | Frozen sources |
| --- | --- |
| Untrained | Experiment Q architecture-aware 226, 7 and 73 |
| Output-only | Historical Character Selection controls 226 and 73 from Q |
| Trained Frozen Core | Historical Character Selection controls 226 and 73 from Q |
| Fully trained | Corrected Character Selection references 226, 7 and 73 from Q |
| Evolution | Q's frozen-core Character Selection winners for absolute, relative and Combined fitness |
| ES | U/V's untrained Projected Q8 incumbents 226, 7 and 73 |

Fit centered PCA independently for each model and tap on discovery features. Report all 64 eigenvalue fractions, cumulative explained variance, entropy effective rank and class separability. Report readouts for dimensions 1 through 32 and 64. Use four-class linear ridge regression on centered features, one common scale from the discovery variance and a fixed regularization λ of 0.01 in the mean squared objective. Also measure a seeded random orthogonal projection and discovery's highest-variance individual neurons at 1, 2, 4, 8, 16, 32 and 64 dimensions. Fit the feature means, components, scale and ridge coefficients on discovery rows only. Score the same fixed readouts on validation and on the position probe. Label these scores as trained diagnostic readouts. Verify that the paired historical Output-only and Frozen Core models share the same two blocks and final normalization. Their activations then reflect the difference in input embeddings at that fixed trunk.

Intervene at the pre-head tap on the 512 base validation rows. Compare the native byte head's unrestricted answers after keeping or removing the first 1, 2, 4, 8, 16 or 32 discovery PCs, keeping a random orthogonal subspace, and keeping or removing the same number of highest-variance neurons. Restore the discovery mean after every centered projection. Measure an additional ± one discovery standard deviation shift on the first PC and a shift of the same Euclidean length along the highest-variance neuron. Report exact match and fraction of answers changed from the unmodified model. Use the same native head arithmetic for the untouched and modified states.

## Parameter space

Use the six architecture-aware starts with seeds 226, 7, 73, 733, 7333 and 73333. For each start compare a full 108,288-coordinate latent FP32/Q8 ES arm with random and Discovery-fitted bases at 16, 64, 256 and 1,024 dimensions. All arms score only the canonically quantized model. They optimize coefficients for `θ = θ₀ + Bz` with `z₀=0`. The full-space arm uses the identity basis. Each scored incumbent can be reproduced from its own coefficients.

Begin with a shared scouting step at each start. Score the root, a full population of 32 perturbations and its proposed FP32 center on discovery. Charge these 34 evaluations to every arm. Use the raw FP32 ES draft from this one step to fit the Discovery basis. Initialize every arm separately at the original root. The scouting models have no eligibility for an arm's incumbent. Reuse the root score. Scouting is physically performed once per seed.

For both reduced bases, sort coordinate hashes from a fixed, per-start SHA-256 seed and assign each coordinate to one column by its rank modulo the dimension. The random basis uses seeded signs. The Discovery basis uses the coefficient of the scouting draft at that coordinate, with seeded signs as a fallback for a zero column. Normalize each column to unit Euclidean norm. The disjoint column support gives a sparse orthonormal basis up to FP32 rounding. Keep `B` fixed after scouting. Scale σ and α in every coefficient space by `sqrt(108288 / dimension)` so the RMS of unquantized sampled weight-space noise matches the full-space arm in expectation.

Use the Experiment U population of 32, weight-space σ = 0.015625 and α = 0.25, six full population-plus-center steps, and the same Combined Fitness and canonical ID tie-break. All 54 runs use exactly 232 discovery evaluations (22,272 logits) including scouting. Record root and candidate scores, center updates, budget accounting, realized Q8 changes and all reconstruction seeds. Evaluate saved canonical winners on the 512-row public bank at seed 74950 after optimization. Report paired raw exact and Combined differences against full space, with seed-level bounds and a fixed paired bootstrap of the mean. Treat a mean raw-exact gain of at least five points and a positive lower bound as evidence of a practically useful gain in this budget. Record the evaluated regions and the basis-construction cost along with the outcomes.
