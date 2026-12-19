# Experiment Q · frozen fitness protocol

Character Selection is the primary task after the retrieval reference result. Retrieval stays in the diagnostic panel so Pair Exact, Order-invariant Exact and all three reaction types are evaluated on applicable examples. Character Selection has no retrieval pairs or record orders. The sealed Phase 7.4 banks are excluded. [Benchmark](phase-7.4-benchmark.md) · [Reference result](phase-7.4-references.md)

## Cohort and banks

- Generate 12 Q8 addresses from the uniform, seeded, architecture-aware and sparse priors at each of seeds 226, 7 and 73.
- Use all 14 gradient-free optimization finalists from the Phase 7.2 frozen selection. Include all six MAP-Elites entrants from the Phase 7.3 frozen selection.
- Use the Phase 7.1 trained Character Selection models and the Phase 7.4 trained retrieval models at seeds 226 and 73, from Full Training, Frozen Core and Output-only. Use canonical Q8 for every model in this experiment.
- Fit three positive Character Selection references from scratch at seeds 226, 7 and 73 on 256 training tags (seed 74001) and the corrected discovery bank. Use Full Training, 600 AdamW steps, batch size 64, learning rate 0.003 and the Phase 7.1 minibatch seed rule. Take the final checkpoint and convert it with the unchanged codec. Freeze all addresses before scoring.
- Evaluate four constant valid answers, one out-of-alphabet constant, first-value and fixed-position policies, the uppercase-query policy on retrieval, and the oracle. On Character Selection, the first-value policy reads the marked field and the fixed-position policy reads the second-last byte. Assign probability 0.99 to the emitted byte and spread the rest uniformly over the other 255 bytes for every synthetic policy. This is a declared diagnostic confidence.

Evaluate all parents and controls on the unchanged public 96-prompt discovery banks (seed 74101) and all 1,024 unseen public validation tags (seed 74201). Use an additional public Character Selection probe with the marked byte before the tag, matched on the validation tags. Use this probe to diagnose format dependence. The baseline rates for flagging weak models are 0.25 raw exact on Character Selection and 1/12 order-invariant exact on retrieval.

## Fitness definitions

All probabilities come from raw 256-byte logits. Higher is better in every row.

| Fitness | Definition |
| --- | --- |
| Target Log Probability | Mean natural log probability of the target over prompts. |
| Answer Mass | Mean probability mass assigned to `ABCD`. |
| Conditional Target Probability | Mean of target probability divided by answer mass for each prompt. |
| Raw Exact Match | Fraction of correct greedy answers. |
| Pair Exact Match | Fraction of correct two-query pairs, per record order. |
| Order-invariant Exact Match | Fraction of record assignments with all four correct answers. |
| Correct Reaction Rate | Character Selection's relevant-value rate. Retrieval uses the unweighted mean of the query, relevant-value and irrelevant-value rates. |
| Combined Fitness | `0.50 × mean target probability + 0.30 × primary exact + 0.20 × correct reaction rate`. Primary exact is raw exact on character and order-invariant exact on retrieval. |

## Analysis and decision

For each applicable objective, compute Pearson and average-rank Spearman for discovery fitness versus discovery primary accuracy, discovery fitness versus unseen-tag validation primary accuracy, and validation fitness versus validation primary accuracy. Show the gradient-free search cohort as the main ranking panel, the complete cohort as a diagnostic, and cohort breakdowns. The search cohort consists of random draws, evolution finalists and MAP-Elites elites, with distinct canonical IDs. Report undefined coefficients for constant vectors. Report a score's fraction of entrants in non-singleton ranks and its fraction of tied pairs. Use rounding to 10 decimal places for tie and rank calculations. Flag every entrant at or above the top-decile score cutoff whose validation primary result is at or below the task baseline. Show the objective's discovery rank and validation result beside each counterexample. These correlations are descriptive.

For local sensitivity use four independent one-code ±1 mutations on each of 12 parents. Take the first three names in lexicographic order from each of random, evolution, MAP-Elites and new Character references. Use mutation seed `744000 + 4 × parent_index + child_index`, with consecutive zero-based indices. Evaluate parent–child changes on both discovery banks and the Character Selection validation bank. Record score-delta signs, median absolute changes, and greedy-byte flips. Count a score change at absolute delta above `1e-10`. Validation differences are reported separately from discovery sensitivity.

Choose the primary search objective using Character Selection's gradient-free cohort. An objective is eligible at Spearman rho ≥ 0.20 for discovery fitness versus validation raw exact and a nonzero response to at least 75% of the Character Selection discovery mutations. Among scores within 0.03 of the highest eligible rho, prefer the lower fraction of top-decile entrants at or below the validation baseline, then the larger rho, then the order of the fitness definitions in this document. If no objective qualifies, use mean target log probability as the prespecified smooth fallback and report the missing evidence. The matched position probe and the sealed confirmation panel play no part in the choice.
