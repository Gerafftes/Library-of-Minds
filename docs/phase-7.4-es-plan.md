# Phase 7.4 · frozen FP32 ES verification plan

[Control inputs and thresholds](results/phase7-4/es-controls/plan.json) · [Qiu et al. v3, Algorithms 1 and 2](https://arxiv.org/html/2509.24372v3#S3)

## Update and variants

Maximize reward. For each iteration, evaluate candidates constructed as `θ + σ εᵢ` from the same immutable FP32 center. Normalize rewards with the population standard deviation (denominator `N`). Recreate the directions from their seeds and accumulate `Σ zᵢ εᵢ` in candidate-index order. Add `(α/N) Σ zᵢ εᵢ` and round to FP32 once per coordinate. The ES-Basic update follows Qiu v3 and has no `1/σ` factor. Rewards, moments and accumulation use FP64.

Use the existing PCG64/NumPy Gaussian stream. Each independent noise seed is `SplitMix64Finalizer(seed + GAMMA × (1 + iteration × independent_directions + slot))` with wrapping 64-bit arithmetic for the mix. Iterations and slots are zero-based. The independent direction uses FP32 Gaussian samples in coordinate order. The seed ledger exports the exact decimal seed for every candidate. A zero-spread iteration logs `skipped_zero_spread`, skips the replay and advances the iteration with a bit-identical center.

| Version | Rule |
| --- | --- |
| `es-basic-v1` | Independent Gaussian directions and reward z-scores. |
| `es-antithetic-v1` | Adjacent positive/negative pairs generated from a common seed. Use all candidate rewards in the z-scores and ordered sum. |
| `es-rank-based-v1` | Replace reward z-scores with centered ascending ranks in `[-0.5,+0.5]`. Equal rewards receive their average rank. |
| `es-layer-scaled-v1` | Multiply each tensor span's FP32 direction by its declared positive scale in evaluation and replay. |
| `es-masked-v1` | Generate directions only on the editable spans, in canonical order. Preserve all frozen bits. The actual Babel masks come from Full Model, Frozen Core and Output-only in the existing mask engine. |

The four additions are local algorithm variants. Candidate evaluation rebuilds each reusable buffer from the unchanged center. The engine installs a new center only after all rewards and new coordinates are finite. The workspace budget includes the owned center, candidate buffers, reduction buffer, reward and rank storage, layout data, and requested stacks for native workers. The evaluator's separate model or data allocations and kernel bookkeeping are outside the ES workspace. Evaluate independent candidates with one or several bounded native workers. Reduce in the same order in every case.

## Frozen controls and pass criteria

Use all five variants at seeds 226, 7 and 73. Run 128 iterations with 32 candidate evaluations per step. Apply the fixed noise, learning rates, starting vectors and layer scales in the JSON plan. Rank utilities have a different range and use a separate fixed learning rate. The masked controls preserve the two supplied sentinel coordinates and expose the same active dimensions as the other variants.

The quadratic objective is negative mean squared distance to the target. Each final mean squared error must be ≤ 0.005 and at most 1% of its starting value. The linear control uses binary signed-logistic reward on 64 deterministic training points and evaluates accuracy and mean logistic loss on 64 disjoint points. The features and labels follow the dyadic affine layout in the plan. Each run must reach at least 98% validation accuracy and loss ≤ 0.22. Evaluate the final center, with intermediate measures for replay.

An independent Python/NumPy implementation must reproduce seed-generated directions, one-step reports and all 30 control trajectories. Absolute tolerance is `2e-6` per FP32 coordinate and `2e-12` on rewards and reward moments. Compare one-step updates for every variant at a nonzero iteration, including exact rank ties and constant reward. Require bit-identical native serial/parallel results, bit-identical frozen coordinates, a resumed run matching an uninterrupted run, and an unchanged center after rejected steps. On the full 108,288-coordinate layout, one 128-candidate step must fit a 2 MiB single-worker workspace. A budget one byte below the calculated minimum must be rejected.

This plan covers the two simple controls in Handoff §23. Transformer, recovery and Q8-evaluated checks belong to the subsequent experiments.
