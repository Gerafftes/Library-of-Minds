# Phase 7.3 behavioral atlas study

At 99,984 logical logits per run, Random Search occupied more cells than MAP-Elites in all 36 paired comparisons. MAP-Elites and Standard Evolution had the same median coverage on both tasks. None of the 18 selected search elites cleared the chance controls in any independent bank. Trained controls solved the fresh base tasks and exposed a failure mode in retrieval when the two records changed order.

The study used the same 10 × 10 atlas and Q8 model architecture throughout. Both discovery profiles cost 48 logical logits. Character Selection used 12 tags and Two-Key Associative Retrieval used two. [Frozen study design](plan.json) · [Atlas metrics](../../behavioral-atlas.md) · [Reproduction commands](../../quality-diversity.md)

## M. Behavior across weight distributions

The pilot mapped 1,000 models per sampler, seed and task across three seeds. The main maps used 2,000 per seed, including the pilot prefix, for 48,000 random model evaluations. They also included 14 optimized Phase 7.2 finalists and 36 trained Phase 7.1 controls. The latter two cohorts came from the previously frozen assessment selection. [Cell counts and elite IDs](mapping-cells.csv)

| Weight sampler | Character Selection cells | Retrieval cells |
| --- | ---: | ---: |
| Uniform Q8 | 9 | 9 |
| Seeded Q8 | 11 | 11 |
| Architecture-aware | 12 | 9 |
| Sparse | 12 | 10 |
| Trained controls | 3 | 4 |

Just 23 of 24,000 character samples and 50 of 24,000 retrieval samples reached the second reaction bin, starting at 0.1. Every random sample fell within the first two reaction bins. In retrieval, 70.0% of sparse draws had output diversity below 0.3, compared with 27.4% of uniform draws. The most common sparse retrieval cell contained 1,756 models. Some occupied cells contained a single model. The observed frequencies describe these samplers and prompts.

Fourteen of 18 trained character models and 12 of 18 trained retrieval models reached the top reaction bin with diversity in `[0.3, 0.4)`. Four balanced correct output symbols give about 0.358 diversity on this bank. Much higher diversity among untrained models therefore often reflects wrong bytes. The older search finalists stayed near the base of the atlas.

![Population maps for both tasks](mapping.png)

## N and O. Paired search and diversity

The 18 search pilots fitted 960 of the requested 1,000 calls. The main runs covered six initialization seeds, three scopes, two tasks and three methods. All 108 runs recorded milestones at 960, 9,984 and 99,984 logical logits. The first two roots in the plan also reached 240,000, for 36 large-tier runs. The main study evaluated 329,976 candidates using 15,838,848 logical logits and 10,560,960 Transformer calls. [Per-root budgets, work and quality distributions](search-by-seed.csv) · [Cell counts, quality and discovery effort](search-cells.csv)

Medians below are across 18 runs per task and method at 99,984 logical logits, with six roots in each of the three mutation scopes. Coverage is the number of occupied cells out of 100. Best accuracy is raw exact for character selection and pair exact for retrieval.

| Benchmark | Method | Occupied cells | QD score | Best accuracy |
| --- | --- | ---: | ---: | ---: |
| Character Selection | Random Search | 8.5 | 1.146 | 23.96% |
| Character Selection | Standard Evolution | 4 | 0.115 | 7.29% |
| Character Selection | MAP-Elites | 4 | 0.125 | 6.25% |
| Retrieval | Random Search | 9 | 0 | 0% |
| Retrieval | Standard Evolution | 6 | 0 | 0% |
| Retrieval | MAP-Elites | 6 | 0 | 0% |

Compared with Standard Evolution, MAP-Elites won six, tied ten and lost two of the 18 coverage comparisons on each task. Compared with Random Search, its median paired difference was five fewer cells in character selection and three fewer in retrieval. Random Search also won all 12 paired coverage comparisons at 240,000. The per-run comparison differs from the pooled union. At 99,984, MAP-Elites found 12 character cells across all roots and masks, compared with 11 for Random Search and nine for Standard Evolution.

The shared search seed repeats the Full Model random newcomer stream across initialization roots. Pooled counts include evaluations from all runs, and the paired coverage comparisons are descriptive.

At the middle cutoff, retrieval median QD was zero for every method and scope, despite occupied and improved cells. The secondary likelihood criterion improved some cells that still solved zero retrieval pairs. The strongest large-tier character result was 50% discovery exact match in one Output-only Standard Evolution run. At that tier all MAP-Elites retrieval runs still solved zero discovery pairs. The three masks alter the reachable results under these budgets and mutation settings. The evidence supports comparisons for this search configuration.

The main search took 648 seconds on an ARM64 Mac with six native workers. The concurrent main mapping job took 270 seconds with three workers. The largest accounted working set was 6.06 MiB per search. Output-only used 48 Transformer calls per uninterrupted trial, then reused those readout inputs. Logical budgets and score comparisons remain separate from that runtime benefit.

![Pooled cells at 99,984 logical logits](search.png)

## P. Independent generalization

The frozen manifest selected nine distinct elites per task across the three search methods and three diversity bands, plus 36 trained controls. It preserves the selection and canonical IDs before evaluating new banks. Each model ran on 64 validation tags and six held-out conditions. The 378 planned model–bank comparisons yield a simultaneous 95% half-width of 27.42 percentage points on rates averaged over tags. The experiment has resolution for large effects. Modest advantages remain uncertain. [Frozen selection](independent-selection.json) · [All banks, controls and intervals](independent.csv)

| Held-out condition | Max search character exact | Max search retrieval pair exact |
| --- | ---: | ---: |
| Fresh prompts | 17.19% | 0.78% |
| New delimiters | 15.23% | 0.39% |
| Changed position or record order | 19.14% | 0.78% |
| New input symbols | 20.31% | 1.17% |
| New target coding | 0.78% | 0% |
| New inputs and targets | 5.86% | 0% |

The Full Training and trained Frozen Core groups each had median 100% fresh primary accuracy for both tasks. Their retrieval pair exact fell to 0% for every model after the swap. The fixed-position query control also went from 100% to 0% under the swap. Every trained arm had 0% under target recoding. These results confirm strong performance on the familiar coding and a material dependence on record order and symbol coding. There was no independently validated model across all six variants.

## Limits and Phase 7.4

The 48-prompt discovery profiles and 10 × 10 grid constrain what can be resolved. The 240,000-logit tier covers two prespecified roots. A coarse or empty cell leaves open what can happen with other prompt distributions, finer bins or mutation operators. The random-search comparator continued global sampling while both evolutionary arms made small local 17-code edits. Testing a prespecified immigrant rate or a multi-scale mutation arm would help isolate their effect on coverage.

For Phase 7.4, use matched record orders during task discovery and reserve new tag and formatting banks for confirmation. Track pair exact match and order-invariant behavior separately from likelihood. Compare coverage and QD on the same logical budget and run a power check before choosing evidence thresholds for generalization.

[Published experiment archives](https://github.com/Gerafftes/Library-of-Minds/releases/tag/phase-7.3) · [Archive checksums](SHA256SUMS)
