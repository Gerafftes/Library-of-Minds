# Phase 7.5 · Paired supervised reference protocol

**Question.** Can one canonical Q8 transformer learn order-independent two-key retrieval after marked-value selection and retain its selection accuracy? This is a feasibility control. No search, architecture change or browser integration is part of the study.

Start at [phase-7.4](https://github.com/Gerafftes/Library-of-Minds/tree/phase-7.4), commit `497e4991f4300650c659ed92827a89d6a3f84fd0`. Use the [closing recommendation](phase-7.4-report.md#10-what-should-phase-75-test), [reference procedure](phase-7.4-references.md#frozen-protocol), [Character Selection controls](phase-7.4-fitness-plan.md#cohort-and-banks) and [tag-level rule](phase-7.4-benchmark.md#confirmation-and-sample-size).

## Before any optimization

Run the public Rust preflight and require byte equality to the tagged report. Require the oracle to solve all four-query groups and Fixed Position to solve none. Check the original ZIP digest and rescore all 96 public prediction arrays (24 models × two precisions × two splits). Compare every metric with the archived values. All 18 trained checkpoints must have fallen short of 95% order-invariant exact on validation in both precisions. Verify the Python fixture, training pool hashes, historical minibatches and the split checks below. Stop on any failed control or split check.

Commit this plan, the [preflight receipt](results/phase7-5/reference/preflight.json) and the training code before fitting. Fit every seed from its untrained FP32 initialization. Historical weights serve only as checksums for reproduction.

## Paired training paths

For each of 226, 7, 73, 733, 7333 and 73333, use two independent copies of the same initialization. Verify the starting weight hashes. Use the existing two-block, 108,288-parameter byte transformer, unrestricted 256-byte head, FP32 CPU training, dropout zero, PyTorch seed 0, two PyTorch threads and the existing full-training update. Each step uses the mean last-byte cross-entropy over 64 examples. AdamW uses learning rate 0.003, betas (0.9, 0.999), epsilon 1e-8 and weight decay 0.01. Keep one optimizer per path for all 1,600 updates, including its moments at the task switch.

| Path | Steps 1–600 | Steps 601–1,600 | Checkpoints eligible for assessment |
| --- | --- | --- | --- |
| A | Character Selection | Retrieval | A-before at 600 and A-final at 1,600 |
| B | Retrieval | Retrieval | B-final at 1,600 |

The first 600 updates reproduce the duration of the established selection control. The next 1,000 match the duration of the earlier retrieval study. Each path gets 102,400 sampled examples per seed. The prompts have different lengths. Compute and retrieval exposure need not match. The paired comparison measures allocating the first 600 steps to selection instead of retrieval.

For each task concatenate the native training bank (seed 74001, 256 tags) and discovery bank (74101, 96 prompts) in that order. This gives 1,120 selection and 12,384 retrieval prompts. Generate a NumPy PCG64 stream per task with seed `initialization + 9000`. Draw int64 indices with replacement with shapes (600, 64) and (1,600, 64). B uses the entire retrieval array. A uses its last 1,000 rows, exactly paired with B at those steps. Compare the three available A-before hashes to the historical Q controls and all six B step-1,000 hashes to the previous full-training controls. B step 1,000 is a training consistency check only.

## Split and checkpoint freeze

Use `order-balanced-byte-tasks-v1`, base format. Fix the two fresh validation seeds now. Before training, check tag IDs alone against each other, both training pools and the public 7.4 validation streams. Include the full 1,024-ID prefix of every previously used validation seed even where the original experiment used fewer. IDs of the confidential 7.4 banks start with `74h`, distinct from `74v`. The two tasks intentionally share training tag IDs. Their prompts differ. Neither task may share any training tag with either test bank.

| Fresh bank | Seed | Tags | Prompts | Primary units |
| --- | ---: | ---: | ---: | ---: |
| Character Selection | 75201 | 1,024 | 4,096 | 4,096 marked values |
| Retrieval | 75202 | 1,024 | 49,152 | 12,288 distinct assignments within tags |

Keep all 18 scheduled checkpoints. No validation-based selection, early stopping, adaptive extensions or retries to improve scores. Export each FP32 checkpoint once with the unchanged Rust `babel-q8-v1` codec and verify its round trip. Freeze the complete addresses, FP32 files and manifest of identities in Git. Verify the committed bytes and record the freeze commit before generating the two fresh prompt banks. Recheck their ordered tag digests, disjointness, structure and controls before scoring any model. Revisions informed by these outcomes need new banks.

## Measurement and decisions

Evaluate both tasks for every checkpoint in FP32 and after decoding its Q8 file. Use the 7.4 batched PyTorch predictor, unrestricted greedy bytes, Rust scoring and two native logit probes of four rows per task, checkpoint and precision (absolute tolerance 0.0002). Also evaluate the complete Q8 banks natively. Report any discrepancies and whether they change the decision. Use the same selection bank for A-before and A-final and the same two banks for all seeds and both paths. Preserve raw predictions for replay.

1. For each distinct ordered assignment of two different values from ABCD, require both queries in both display orders to be correct. Average the 12 binary group hits per tag. Use the 1,024 tag averages as observations, including any failures. Retain the conservative 7.4 per-test alpha of 0.05/414 for this new panel of 36 retrieval readouts. Compute the one-sided Hoeffding lower bound `max(0, mean − sqrt(ln(414/0.05)/(2 × 1024)))`. The bound must be strictly above `1/12 + 0.10`. This requires at least 3,069 of 12,288 groups.
2. Within each seed and precision compute selection loss as A-before raw exact minus A-final raw exact. The observed loss must be at most 10 percentage points, at most 409 net lost hits out of 4,096. Count newly lost and newly gained hits separately. Retention uses the observed difference. The bound in step 1 applies to retrieval.
3. The positive control succeeds if at least one A-final **Q8 address** meets both criteria for its own seed. Report every pass and failure. Never combine scores from different seeds, addresses or precisions. Show the analogous FP32 comparison as a diagnostic. Report B separately without assigning it A's retention baseline.
4. For each path separately, the stricter 7.4 reliability criterion requires at least 95% order-invariant exact (11,674 groups) at the final checkpoint for every seed in both precisions. Show per-precision counts. Report the six paired A-final minus B-final differences, means, medians and descriptive 95% bootstrap intervals for the means over all 6⁶ resamples. Six pairs cannot establish the registered 17-of-18 method claim.
5. Break down raw retrieval hits by query and display order, both-query hits by order, repeated answers across queries, and four-row hits. A qualifying control warrants designing a later curriculum search experiment. If none qualifies, diagnose which behavior failed before extending search.
