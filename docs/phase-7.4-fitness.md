# Experiment Q · fitness analysis

[Frozen protocol and selection rule](phase-7.4-fitness-plan.md) · [Benchmark and controls](https://github.com/Gerafftes/Library-of-Minds/blob/phase-7.4/docs/phase-7.4-benchmark.md)

## Decision

Use **Combined Fitness** (`order-balanced-fitness-v1`, field `combined`) for the next Character Selection search. It is the prespecified sum of 0.50 × mean target probability, 0.30 × primary exact and 0.20 × correct reaction rate.

On the 30 gradient-free models, Combined had Pearson `r = 0.976` and Spearman `ρ = 0.811` between discovery fitness and validation raw exact. It changed under 40 of 48 one-code mutations. Raw Exact had a slightly higher transfer rho (`0.817`), but 25 of the 30 entrants shared discovery ranks and none of the 48 edits changed discovery accuracy. Combined and Answer Mass were in the frozen 0.03-rho shortlist and each had two of three top entries at or below baseline. Combined won on rho (`0.811` versus `0.806`).

The strongest search-cohort validation score was 25.12% raw exact for Character Selection, against a 25% constant baseline. Retrieval peaked at two complete groups out of 12,288. These rankings describe variation among weak candidates. Use raw task outcomes and the independent confirmation rule to judge a later search.

## Comparisons

The panel has 45 distinct full Q8 addresses and the scripted controls. It includes 12 random draws, 12 evolution finalists, six MAP-Elites entrants, six historical Character Selection references, six recent retrieval references and three Character Selection anchors trained on the corrected format. Fourteen archived evolution entries yielded 12 distinct addresses. Two Output-only addresses each appeared under both the absolute and relative conditions. The audit manifest keeps those aliases.

The table gives discovery fitness versus unseen-tag validation primary accuracy on the 30 gradient-free models. Primary accuracy is raw exact on Character Selection and order-invariant exact on retrieval. “Tied” counts entrants in shared discovery ranks. The last column per task counts entries at or above the top-decile score cutoff that are at or below baseline. Each cutoff includes ties. The correlation is undefined when either vector is constant.

| Fitness | Character Pearson / Spearman | Character tied | Character misleading | Retrieval Pearson / Spearman | Retrieval tied | Retrieval misleading |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Target Log Probability | 0.485 / 0.555 | 0/30 | 2/3 | 0.338 / 0.311 | 0/30 | 3/3 |
| Answer Mass | 0.912 / 0.806 | 0/30 | 2/3 | 0.792 / 0.311 | 0/30 | 3/3 |
| Conditional Target Probability | 0.658 / 0.502 | 0/30 | 2/3 | 0.068 / 0.204 | 0/30 | 3/3 |
| Raw Exact | 0.914 / 0.817 | 25/30 | 2/3 | 0.420 / 0.556 | 27/30 | 3/3 |
| Pair Exact | — | — | — | undefined | 30/30 | 30/30 |
| Order-invariant Exact | — | — | — | undefined | 30/30 | 30/30 |
| Correct Reaction Rate | 0.862 / 0.456 | 30/30 | 29/30 | 0.421 / 0.556 | 27/30 | 3/3 |
| Combined | 0.976 / 0.811 | 0/30 | 2/3 | 0.763 / 0.311 | 0/30 | 3/3 |

Character Selection has no retrieval pairs or record orders. All eight objectives apply to retrieval. The JSON includes within-bank correlations, cohort breakdowns, tied-pair counts and the full misleading-score lists. The CSV gives per-model ranks, validation performance and the matched character probe. [Analysis JSON](results/phase7-4/fitness-q/analysis.json) · [Rankings CSV](results/phase7-4/fitness-q/rankings.csv)

The evolution finalist `evo-character-output-absolute` placed third by Combined on Character Selection discovery (score 0.05954), then reached 6.45% validation raw exact. The two highest Character Selection Answer Mass entrants after the best validation model, `evo-character-frozen-absolute` and `evo-character-frozen-relative`, allocated approximately 27% of their probability to the valid alphabet and scored about 10% raw exact on validation.

## Shortcut controls

The constant `A` policy assigns 99.01% of its probability to the valid alphabet, exactly matching the oracle's Answer Mass. It gets 25% of individual answers and zero complete retrieval groups. The fixed-position retrieval policy also assigns 99.01% answer mass. Its 50% Pair Exact falls to 0% on the four-row Order-invariant Exact criterion. The matched Character Selection position probe moves the marked byte before the tag. Reading the old byte position falls from 100% to 0%, while the oracle stays at 100%.

All three newly trained character anchors score 100% on unseen tags in the familiar layout and 25.00–25.42% on the position probe. Their reference status is limited to the familiar layout. The preflight and controls meet acceptance point A for distinguishing these shortcuts on the designated diagnostics. No sealed bank was evaluated.

## One-code sensitivity

The 48 perturbations each changed one Q8 code by exactly one unit. Their sources include random draws, evolution finalists, MAP-Elites entrants and trained character anchors. Each discovery metric was evaluated on the parent and child on the same prompts.

| Character fitness | Changed out of 48 | Up / down | Median absolute delta |
| --- | ---: | ---: | ---: |
| Target Log Probability | 41 | 20 / 21 | 1.14e-5 |
| Answer Mass | 43 | 23 / 20 | 2.13e-7 |
| Conditional Target Probability | 34 | 24 / 10 | 2.04e-7 |
| Raw Exact | 0 | 0 / 0 | 0 |
| Correct Reaction Rate | 0 | 0 / 0 | 0 |
| Combined | 40 | 24 / 16 | 2.84e-8 |

Two edits changed any greedy output on Character Selection discovery. On the full Character Selection validation bank, 16 edits changed at least one greedy byte (64 flips total). One edit changed raw exact, by a decrease of 0.098 percentage points. Retrieval discovery's greedy bytes stayed fixed across all edits and its Combined score moved for 44 of 48 edits. The measurements show a smooth local signal. Whether a positive fitness step improves raw task performance remains open.

## Reproduce

Use the [reference Python environment](reference.md#regenerate-test-fixtures) and the original release ZIPs. Preparation checks archive hashes and canonical model identities. It records multiple historical entries for the same address as aliases, so a model is counted once. The native tool accepts only the versioned development banks in this experiment.

```sh
python3 scripts/fetch-archives.py 7.4
cargo build --locked --release --manifest-path crates/mind-engine/Cargo.toml \
  --example fitness_q --example retrieval_references
engine=crates/mind-engine/target/release/examples/fitness_q
converter=crates/mind-engine/target/release/examples/retrieval_references
run=$(mktemp -d)
python tests/reference/fitness_q.py prepare "$engine" "$converter" \
  /path/to/phase7-2-independent-assessment.zip \
  /path/to/phase7-3-independent.zip "$run"
"$engine" run "$run/cohort.json" 6 > "$run/scores.jsonl"
python tests/reference/fitness_q.py analyze "$run" "$run/report"
```

The [audit archive](https://github.com/Gerafftes/Library-of-Minds/releases/download/phase-7.4/fitness-q-audit.zip) contains the frozen cohort manifest, all evaluated parent addresses, the three new Character Selection checkpoints and training records, and the raw native scores and mutation probes. After extraction into a fresh directory, rerun `analyze` using that directory as the input. [Artifact checksums](results/phase7-4/fitness-q/SHA256SUMS)
