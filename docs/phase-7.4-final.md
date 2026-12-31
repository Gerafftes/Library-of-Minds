# Phase 7.4 · Experiment Y · Final comparison and generalization

[Frozen experiment plan](phase-7.4-final-plan.md) · [Benchmark decisions from Auftrag 2](https://github.com/Gerafftes/Library-of-Minds/blob/phase-7.4/docs/phase-7.4-benchmark.md) · [ES and Q8 pilots](phase-7.4-es-transformer.md) · [Subspace pilot](phase-7.4-subspace.md) · [MAP-Elites selection](phase-7.4-atlas.md)

All 288 paired search streams finished at both fitted budgets. The 48 frozen search finalists had zero qualifying held-out banks. The fully trained Character Selection reference qualified on three banks. Zero of the 56 slots passed the all-seven rule.

## Matched evaluation budgets

The eight admitted arms use untrained canonical Q8 roots at seeds 226, 7, 73, 733, 7333 and 73333 on both tasks and all three masks. The 288 search streams each contribute two public checkpoints. The main and extended caps count 144 logical logits per candidate, consisting of the 96 current discovery prompts and 48 historical atlas prompts. They also count every 3,072-logit public validation checkpoint. The trained and untrained controls enter the reserved assessment as separately labeled references.

| Tier | Candidate evaluations | Discovery logits | Public validation logits charged | Fitted total |
| --- | ---: | ---: | ---: | ---: |
| Main | 661 | 95,184 | 3,072 | 98,256 |
| Extended | 1,618 | 232,992 | 6,144 | 239,136 |

FP32 ES uses FP32 optimization rewards and canonical Q8 models for the passive atlas and public evaluation. The other arms use canonical Q8 for both. Historical production inference retains its original code path. The native batch evaluator shares exact causal prefixes and preserves the original sum order for each output coordinate. The scalar and accelerated pilot produced identical candidate traces and exports in 48 runs. The resource logs track process peak RSS and time separately from the per-run accounted working set. Shared frozen readout setup is charged once per stratum in physical totals, and profile cache hits follow the fixed arm order. Per-run candidate generation, scoring and update times describe this execution schedule. Cache hits, avoided prefix work, logical prompt bytes and physically advanced byte positions are accessible in the cost records.

## Public comparison

The table gives median Q8 primary exact over the six paired Full Model roots for Character Selection. Full Model Retrieval medians were 0% for all eight methods at both budgets. The figure covers all three masks and shows min–max whiskers.

| Method | Character main | Character extended |
| --- | ---: | ---: |
| Random Search | 22.23% | 22.23% |
| Standard Evolution | 0.00% | 2.20% |
| Multi-scale Evolution | 13.17% | 22.90% |
| Original MAP-Elites | 0.00% | 0.36% |
| MAP-Elites with 50% newcomers | 15.35% | 15.30% |
| FP32 ES, exported as Q8 | 25.00% | 25.00% |
| Latent FP32/Q8 ES | 25.00% | 25.00% |
| Projected Q8 ES | 25.00% | 25.00% |

Across masks, the best Character Selection result was 26.17% at the main budget and 32.49% at the extended budget. The extended result came from Output-only Projected Q8 ES at seed 73. The best Retrieval results were 0.52% and 0.39% order-invariant exact at the two budgets. At both public checkpoints every model fell below its registered validation target. Time to target therefore remained censored.

On Full Model Character Selection, each ES mode beat Standard Evolution by more than ten points in all six paired starts at both budgets. The paired mean gains were 24.91 points at the main budget and 22.54 at the extended budget, with descriptive 95% resampling intervals of 24.75–25.00 and 20.65–24.27 points. All three ES medians matched the constant-answer reference at 25%. In Retrieval, all six Full Model differences for ES versus Standard Evolution were zero at both budgets. Multi-scale Evolution cleared the ten-point comparison margin in three of six Character Selection starts at the main budget and five of six at the extended budget.

At the extended budget on Full Model, the median historical atlas cell counts were 9.5 for Random Search, 5.5 for original MAP-Elites and 10 for MAP-Elites with 50% newcomers on Character Selection. The same methods had medians of 8.5, 5.5 and 8 on Retrieval. No registered Full Model MAP-Elites versus Random Search pair exceeded the gain of five cells. The dotted lines in the figure show the task-specific reference rates.

![Public validation medians and ranges](results/phase7-4/final-y/public-comparison.png)

[Individual Q8 results and costs](results/phase7-4/final-y/by-run.csv) · [Paired differences per seed](results/phase7-4/final-y/paired-by-seed.csv) · [Registered practical margins](results/phase7-4/final-y/registered-differences.csv) · [Censored cost endpoints](results/phase7-4/final-y/cost-to-target.csv) · [Separate recovery pairs](results/phase7-4/final-y/recovery-comparison.csv)

## Decision rules

Character Selection uses raw exact as its primary rate. Retrieval requires all four outputs for both queries in both record orders to be correct for each assignment. The reserved panel contains 1,024 tags per task and condition. The family has 392 model-bank decisions and 22 method slots. The one-sided simultaneous radius is about 6.64 percentage points. A bank qualifies when its lower bound exceeds the applicable baseline plus 10 percentage points. This requires an observed primary rate above about 41.64% for Character Selection and 24.97% for Retrieval. A model qualifies across all seven conditions as a single frozen finalist.

The six matched roots provide descriptive method estimates and strict practical win counts. The separate method confirmation design from Auftrag 2 requires 17 practical wins of 18 independent pairs. Its margins are 10 points of primary accuracy, five atlas cells or a saving greater than 20% for the validation target. The two public milestones include the validation cost in the endpoint. A missed target is censored at the last budget, and a proposed arm that misses contributes a loss. The separate U/T Recovery comparison gave Latent Q8 three practical wins in eight trained-root pairs at 22,272 discovery logits.

## Sealed confirmation

The deck was frozen in `c2f01b93cadfb7feb340da0bccf703e7827d62a7` before the first access. It has 48 search slots and eight controls. Each search slot was chosen from the six main-budget runs within its task, method and mask. The assessor checked the committed addresses, its executable hash and the 14 regenerated bank hashes against the original commitments. Duplicate addresses were assessed once per task and condition and kept their allocated slots in the decision family. [Frozen deck](results/phase7-4/final-y/finalists.json) · [Exposure receipt](results/phase7-4/final-y/exposure.json)

The highest search score on each bank can come from a different frozen finalist. All 392 logical slot–bank decisions retain their place in the family. The assessor evaluated 27 distinct addresses per task.

| Reserved bank | Best search · Character raw exact | Best search · Retrieval order-invariant exact | Fully trained Character reference |
| --- | ---: | ---: | ---: |
| Fresh tags, base format | 25.49% | 0.293% | 100% |
| New wording | 25.00% | 0.000% | 25% |
| New delimiters | 25.00% | 0.016% | 100% |
| Changed order | 25.61% | 0.244% | 25% |
| New input symbols | 25.00% | 0.041% | 50% |
| Recoded targets | 0.98% | 0.000% | 0% |
| Joint recoding | 1.39% | 0.000% | 0% |

The fully trained Character Selection reference qualified on base, delimiters and new input symbols. The highest trained Retrieval control score was 1.12% order-invariant exact on the delimiter bank. The paired tag comparisons in the reserved results are descriptive differences between two frozen models on identical tags.

![Reserved-bank accuracy for public-ranked search and trained controls](results/phase7-4/final-y/heldout-confirmation.png)

[Individual held-out decisions](results/phase7-4/final-y/heldout-by-bank.csv) · [All-seven outcomes](results/phase7-4/final-y/heldout-by-model.csv) · [Paired tag differences](results/phase7-4/final-y/heldout-paired-tags.csv) · [Bank work counters](results/phase7-4/final-y/heldout-work.csv)

## Observed work

| Phase | Logical logits | Physical Transformer paths | Physical head readouts | Processed prompt bytes |
| --- | ---: | ---: | ---: | ---: |
| Search through extended budget | 67,101,696 | 41,637,072 | 62,445,072 | 216,674,295 |
| Public checkpoint validation | 1,769,472 | 1,769,472 | 1,769,472 | 10,346,976 |
| Reserved confirmation | 10,436,608 | 10,063,872 | 10,063,872 | 52,772,769 |

A physical Transformer path advances the uncached suffix for a prompt. Processed prompt bytes count those causal token steps. The search reused 33,501 whole or partial discovery profiles. Measurements from the eight-worker process give 991.9 seconds and 83.2 MiB peak RSS for discovery, 38.8 seconds and 29.7 MiB for public validation, and 460.8 seconds and 187.4 MiB for the reserved assessment. Individual runtimes, active update work, independent performance, seed-level minima and maxima, sample standard deviations and paired intervals are available in the results. [Statistics and cost accounting](results/phase7-4/final-y/summary.json)

## Reproduce the analysis

The archive replay regenerated the tables byte for byte from the discovery and assessment receipts. The confirmer's exposure receipt binds the results to the frozen Git commit and the original bank commitments. The analysis uses the saved per-tag outcomes. The custody key and plaintext banks remain in the private assessment workflow. Native Rust tests and Native/WASM inference and atlas parity passed.

```bash
python3 scripts/fetch-archives.py 7.4
evidence=docs/results/phase7-4/final-y
replay=$(mktemp -d)
for part in resource-audit search-character search-retrieval heldout-audit; do
  unzip -q "$evidence/$part.zip" -d "$replay"
done
python tests/reference/final_y_report.py "$replay" "$replay/tables" "$evidence/finalists.json"
cp "$evidence/finalists.json" "$replay/tables/finalists.json"
python tests/reference/final_y_plots.py "$replay/tables"
```

[Character Selection search archive](https://github.com/Gerafftes/Library-of-Minds/releases/download/phase-7.4/search-character.zip) · [Retrieval search archive](https://github.com/Gerafftes/Library-of-Minds/releases/download/phase-7.4/search-retrieval.zip) · [Sealed assessment receipts](https://github.com/Gerafftes/Library-of-Minds/releases/download/phase-7.4/heldout-audit.zip) · [Pilot and resource evidence](https://github.com/Gerafftes/Library-of-Minds/releases/download/phase-7.4/resource-audit.zip) · [SHA-256 checksums](results/phase7-4/final-y/SHA256SUMS)
