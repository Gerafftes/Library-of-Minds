# Phase 7.5 · Paired curriculum search

**Draft · pilot on hold.** Does spending part of a fixed search budget on Character Selection (C) improve order-independent two-key Retrieval (R) over direct R search?

## Pilot gate

The [supervised reference study](phase-7.5-reference.md#scores-by-seed-and-precision) found zero joint passes across six paired starts. The pilot remains on hold.

The supervised reference report must document both [start criteria](phase-7.4-report.md#10-what-should-phase-75-test) on fresh tags for **one frozen A-final Q8 address**. Record its seed, address digest and both results under the [reference plan](phase-7.5-reference-plan.md#measurement-and-decisions).

- **R** — one-sided lower confidence bound strictly above `1/12 + 0.10` (at least 3,069/12,288 groups).
- **C** — raw exact loss of at most 10 percentage points (pp) against the same seed’s A-before Q8 checkpoint (at most 409 net lost hits out of 4,096).

**No joint pass, no pilot.** The numbers below are proposals. After a pass, use the report to finalize switch thresholds, checkpoints, stage cap, total budget, pair count, decision margins and bank sizes, conditions, seeds and commitments. Freeze protocol, code and configuration before the first pilot.

## One paired run

Use [Experiment Y](phase-7.4-final-plan.md) seeds 226, 7, 73, 733, 7333 and 73333. For each `s`, give both arms byte-identical copies of the untrained Q8 root `encode_weights(&generate_weights(s))`. Verify the hashes. Choose **Projected Q8 ES** with the Full Model mask. It scores projected proposals and carries a Q8 center across tasks without a parent archive. Share the ES seed `1,091,001 + 16s`, population 32, σ = 0.015625, learning rate 0.25 and perturbation indices across arms.

1. **A starts on C. B starts and stays on R.** Score the root, then run 20 complete updates of 32 perturbations plus one scored projected center. Use [Combined Fitness](phase-7.4-fitness-plan.md#fitness-definitions) on the active fixed discovery bank. Keep the highest score seen on that task, breaking ties by smallest canonical ID.
2. **Check after updates 4, 8 and 12.** Score both incumbents on two new, matched C discovery banks per check (24 tags × all four values each). Switch A at the first check `t` with ≥34/96 raw hits, including ≥6/24 per value, **on each bank**. This excludes the [25% constant-answer plateau](phase-7.4-report.md#5-can-es-beat-earlier-methods). All B checks and A’s post-switch checks are diagnostic only.
3. **If A misses all checks**, force the switch at `t = 12`. Flag the miss, keep the pair and spend the remaining eight updates on R.
4. **At t** save both pre-switch incumbents. In each arm rescore the center and incumbent on R discovery, even if identical. Rank these two by R Combined alone to initialize the R incumbent. Continue from the existing projected center without resetting the ES stream. B’s ranking must be unchanged.

## Logical budget per arm

One prompt costs one next-byte logit vector, including cache hits, repeated addresses and skipped updates. Each discovery evaluation costs 96 vectors for C (24 × 4) or R (2 × 12 × 2 × 2). Omit Y’s 48 historical atlas prompts throughout. Log task, purpose, step, address and cumulative charge separately from physical work.

| Charge | A · C | A · R | B · C | B · R |
| --- | ---: | ---: | ---: | ---: |
| Root and updates | 96 × (1 + 33t) | 96 × 33 × (20 − t) | 0 | 96 × 661 |
| All switch checks | 6 × 96 | 0 | 6 × 96 | 0 |
| Transition rescoring | 0 | 2 × 96 | 0 | 2 × 96 |
| C retention, before and final | 2 × 768 × 4 | 0 | 2 × 768 × 4 | 0 |
| Final R validation | 0 | 64 × 48 | 0 | 64 × 48 |
| Fresh R confirmation | 0 | 1,024 × 48 | 0 | 1,024 × 48 |

Both spend **73,440** through validation and **122,592** including confirmation for every `t`. At `t = 8`, A spends 32,160 on C and 90,432 on R. B spends 6,720 on C and 115,872 on R. Reserve all checks up front. No partial batches, refunds or extra attempts.

## Readouts and decision

Use `order-balanced-byte-tasks-v1`, base format and greedy decoding over all 256 bytes. Share banks across arms and seeds. Require disjoint tag IDs across banks and exclude all prior study and reference tags. For R, count a hit only when both queries (`a`, `b`) succeed in **both record orders**. Average the 12 assignments of distinct values from `ABCD` per tag, then average tags.

**Validation.** Measure C raw exact on the same bank for both arms at `t` just before rescoring and after update 20. Report loss as before minus final. Score final R on separate validation tags. Validation never affects search or selection.

Freeze **every pair’s two final R incumbents** before confirmation access. Commit canonical files, IDs, hashes, pair assignments and a manifest binding protocol, evaluator and fresh bank commitment. Verify the freeze, log exposure, then verify the bank before scoring. Revisions after exposure need new data.

**Primary endpoint.** Compare final order-invariant R exact on fresh confirmation tags at equal total cost. Report each `R(A) − R(B)`, switch step, forced switch, C loss and task cost. Give the mean over all six pairs and a descriptive 95% bootstrap percentile interval over all 6⁶ paired resamples.

**Decision.** Recommend independent replication only if the mean gain exceeds 10 pp and at least four pairs meet both conditions (A switched without forcing and gained >10 pp over B). Otherwise report whether switching or transfer fell short. Six pairs cannot establish a [confirmatory method claim](phase-7.4-benchmark.md#method-decisions).

## Minimum implementation and checks

- Add a paired scheduler and ledger using the [Y runner](../crates/mind-engine/examples/final_y/search.rs) patterns for `run_stratum`, `es`, `ArmRun::measure` and `snapshot`. Override the task-dependent seed. Scope scores to bank and address. Reset the winner on task change.
- Use [Bank](../crates/mind-engine/src/benchmark/retrieval.rs) constructors `discovery`, `validation_prefix` and `held_out`. Use [fitness::evaluate](../crates/mind-engine/src/benchmark/retrieval/fitness.rs) predictions for per-value checks and [BankEvaluator](../crates/mind-engine/src/behavior/final_eval.rs) for Combined and `score_predictions`. Adapt [Y’s freeze and exposure checks](../crates/mind-engine/examples/final_y_confirm.rs) to the new manifest.

Before launch test paired replay, budget equality at every switch and forced miss, threshold boundaries, duplicate IDs and reversed C/R rankings. Reject split overlap, incorrect row counts, changed digests or premature access. Require R oracle 100%, fixed position 0% and zero credit for a three-of-four group.
