# Phase 7.4 benchmark and preflight

This protocol fixes the task definitions and confirmation rules before model evaluation. The [preflight report](results/phase7-4/preflight.json) contains the raw control counts, expected rates, seeds and thresholds. The archived Phase 7.1–7.3 benchmarks remain available for reproducing the earlier results. [Technical handoff](phase-7.4-handoff.md)

## Tasks and metrics

`order-balanced-byte-tasks-v1` uses raw greedy next-byte predictions over all 256 bytes. Character Selection asks for the marked value. Retrieval asks for the value associated with key `a` or `b`, as in `ABCD>ABCD;r<tag>|aAbB?a=`. The prefix pairs input symbols with their output codes by index. Each tag contains the complete cross of the two keys with the four value classes, subject to distinct values within each record pair. Each key has each value equally often. The same assignment appears in both record orders, with both queries per order. Distinct values make every query flip a target-changing check.

The discovery bank uses seed 74101 and 96 logits per complete candidate for either task. Character Selection uses 24 tags × 4 values. Retrieval uses two tags × 12 distinct assignments × two orders × two queries. This gives retrieval both orders on each of the two tags used per candidate in Phase 7.3. Refit search budget cutoffs to complete 96-logit candidates when using this bank. Validation uses seed 74201 and 1,024 new tags per task.

| Metric | A hit requires |
| --- | --- |
| Raw exact | The predicted byte equals the target. |
| Pair exact | Both queries for the same assignment in one record order are correct. |
| Order-invariant exact | All four queries for the same assignment across both record orders are correct. |
| Query reaction | With records and order fixed, both answers follow the two different queries. This uses the same pairs as Pair Exact. |
| Relevant-value reaction | With query, order and distractor fixed, answers follow the change to the requested value. |
| Irrelevant-value invariance | With query, order and requested value fixed, the answer stays correct after the distractor changes. |

Each counterfactual pair is counted once. Character Selection reports raw exact and the relevant-value reaction. The primary metric is raw exact for Character Selection and order-invariant exact for Retrieval. A tag contributes the fraction of correct primary units within it.

## Preflight controls

Each control reads the same ordered rows as the model evaluator. The oracle parses the displayed records and looks up the queried key before applying the declared codebook. The copy shortcuts return bytes from the prompt. The constant control tests each valid answer and an out-of-alphabet byte.

| Retrieval control | Raw exact | Pair exact and query reaction | Order-invariant exact | Relevant-value | Irrelevant-value |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform byte | `1/256` | `1/256²` | `1/256⁴` | `1/256²` | `1/256²` |
| Random valid answer | `1/4` | `1/16` | `1/256` | `1/16` | `1/16` |
| Constant valid answer | `1/4` | 0 | 0 | 0 | `1/4` |
| First displayed value | `1/2` | 0 | 0 | `1/2` | `1/2` |
| Fixed position, first for `a` and second for `b` | `1/2` | `1/2` | 0 | `1/2` | `1/2` |
| Uppercase query, `a ↦ A` and `b ↦ B` | `1/4` | `1/12` | `1/12` | 0 | `1/4` |
| Lookup oracle | 1 | 1 | 1 | 1 | 1 |

The table gives exact rates for deterministic controls and expectations for independent random draws. Validation checks the stochastic controls within a two-sided 99% simultaneous Hoeffding tolerance over 16 control metrics, with tags as the bounded observations. The invalid constant must score zero throughout. Only the oracle may qualify on retrieval. Copying the marked symbol is a positive control for Character Selection and gets full credit there.

## Confirmation and sample size

The retrieval baseline is `1/12`, the strongest order-invariant shortcut in preflight. The character baseline is `1/4`. These baselines apply across all reserved conditions. Require each held-out bank's one-sided lower bound to exceed its baseline by 10 percentage points. Report the individual banks even if the all-bank decision fails. This decision tests generalization across the entire declared panel.

The confirmatory family reserves 414 one-sided tests with Bonferroni family alpha 0.05. It includes 392 model-bank tests and 22 method comparisons. The 392 slots cover up to 28 immutable finalists per task across seven banks. Per task, reserve one slot per arm and mask for the eight methods in handoff §35 across three masks, one per trained reference arm, and one untrained control. Choose each finalist by a fixed criterion on development data and record its full address before the first held-out access. Unused and duplicate slots stay in the correction. Additional models or comparisons require another preregistration and fresh confirmation data.

For primary rates bounded by `[0,1]`, the sampling unit is the mean within a tag. Subtract `sqrt(ln(414/0.05)/(2n))` from the mean across tags. This treats the prompts, pairs and counterfactuals within a tag as dependent. The bank-level guarantee allows dependence between different models and conditions on the shared tags. A true gain of 20 points over baseline gives a 10-point gap to the required practical margin. For at least 90% per-bank power at that gain, Hoeffding requires `ceil((sqrt(ln(414/0.05)) + sqrt(ln(10)))²/(2 × 0.10²)) = 1,022` independent tags. Each bank reserves 1,024. The resulting radius is 6.64 percentage points. The all-bank rule has a separate joint power that can be lower.

## Method decisions

Use the established six roots for development. For each confirmatory method contrast, plan 18 independent pairs with fresh root and search seeds. Pair arms within a trial on initialization, task bank, mask and fitted logical budget except where the mask is the experimental factor. Run the fixed methods and scoring rules on the reserved validation bank after freezing configs. Each paired win must exceed the prespecified margin. A one-sided exact binomial test at `0.05/414` requires at least 17 practical wins of 18. Ties and gains at the margin count as losses. Report smaller runs descriptively.

| Prespecified contrast per task | Scope and endpoint | Strict win margin |
| --- | --- | --- |
| FP32 ES vs Standard Evolution | Full Model, exported Q8 primary rate at matched budget | +10 pp |
| Latent FP32 with Q8 evaluation vs Standard Evolution | Full Model, Q8 primary rate at matched budget | +10 pp |
| Projected Q8 ES vs Standard Evolution | Full Model, Q8 primary rate at matched budget | +10 pp |
| Low-dimensional ES vs FP32 ES | Full Model, exported Q8 primary rate at matched budget | +10 pp |
| Multi-scale vs Standard Evolution | Full Model, Q8 primary rate at matched budget | +10 pp |
| Original MAP-Elites vs Random Search | Full Model, occupied cells per run on the original 10 × 10 atlas | +5 cells |
| Improved MAP-Elites vs Random Search | Full Model, same atlas and budget | +5 cells |
| Frozen Core vs Full Model | Standard Evolution, Q8 primary rate at matched budget | +10 pp |
| Frozen Core vs Full Model at matched target | Standard Evolution, logical logits to reach the validation target | 20% fewer |
| Latent FP32 with Q8 evaluation vs Standard Evolution at matched target | Full Model, logical logits to reach the validation target | 20% fewer |
| Latent FP32 with Q8 evaluation vs Standard Evolution in recovery | Same damaged Q8 root, primary rate at matched budget | +10 pp |

The cost endpoint is the first prespecified milestone with a validation lower bound above baseline + 10 points. Charge every validation call to both methods' budgets. A trial where the proposed method misses the target is a loss. If the proposed method reaches it and the comparator misses it, count a win only when the proposed method used more than 20% fewer logical logits than the comparator's full allotted budget. A comparator miss remains censored. Fix the actual milestone schedule and recovery damage before these trials.

- **Evolution Strategies.** Require the quadratic and linear controls and the independent update check to pass. Continue ES if a prespecified quality or cost contrast passes on untrained starts. A passing recovery contrast justifies further recovery experiments with trained provenance.
- **Frozen Core.** Continue if either quality or cost contrast passes. A subspace proposal may also advance to a pilot when a discovery-fitted projection yields a specific parameter mask or basis and a prespecified validation ablation with a 10-point primary-rate effect to test.
- **MAP-Elites.** Continue optimization if the coverage contrast passes or a frozen elite qualifies across all seven held-out banks. The passive atlas remains a diagnostic. Report the cell union separately.
- **Curriculum.** Begin after the benchmark preflight passes, the landscape and MAP-Elites experiments report which tested mechanisms explain the observed failures, and a two-stage positive control passes. Train on marked-value selection followed by balanced retrieval, then require a fitted reference to qualify on fresh order-invariant retrieval and to remain within 10 points of its selection validation score. The control checks the measuring procedure for a curriculum comparison.

## Held-out commitments

[The public manifest](results/phase7-4/held-out-sha256.json) commits to 14 banks. Each task has fresh tags in the base format, a wording change, changed delimiters, changed field order, new input symbols, new target codes, and joint input/output recoding. The order condition moves the query before the records and still includes both record orders. For Character Selection it moves the marked symbol before the tag. Conditions share tags and value assignments so each change can be analyzed on matched rows. Input symbols use `JKLM` and targets use `WXYZ` when recoded. The target-only bank changes the output half of the codebook prefix and keeps the task body byte-identical.

The native tool generates a 32-byte OS-random key and persists it once in the owner-only directory `../phase-7.4-held-out-v1` outside the checkout. It writes SHA-256 commitments to the compact UTF-8 JSON serialization of each bank, with no trailing newline in the hashed payload. Plaintext banks are generated in memory for hashing. The checkout contains the commitments and protocol. Preserve the private key for the confirmation stage. Access at that stage requires a frozen manifest of the selected addresses, bank hashes, evaluator and decision rules. Record any assessment as exposure. A revised method after exposure uses newly reserved banks.

From the repository root, reproduce the public preflight and verify the private commitments with the current custody directory. The verification command emits no prompts or labels.

```sh
cargo build --locked --release --manifest-path engine/Cargo.toml --example retrieval_preflight
preflight=engine/target/release/examples/retrieval_preflight
"$preflight" preflight > /tmp/phase-7.4-preflight.json
cmp /tmp/phase-7.4-preflight.json docs/results/phase7-4/preflight.json
"$preflight" verify-seal ../phase-7.4-held-out-v1 docs/results/phase7-4/held-out-sha256.json
```
