# Phase 7.4 · Why the searches stalled

[Report with linked evidence](https://github.com/Gerafftes/Library-of-Minds/blob/phase-7.4/docs/phase-7.4-report.md) · [Prerelease](https://github.com/Gerafftes/Library-of-Minds/releases/tag/phase-7.4) · [Reproduce the results](phase-7.4-reproduction.md) · [Acceptance evidence](#acceptance-evidence)

**None of the 48 search finalists passed even one reserved test bank.** The fully trained Character Selection reference passed three of seven. No model passed all seven. The clearest clue came from the public comparisons. Evolution Strategies (ES) consistently beat Standard Evolution on Full Model Character Selection, yet all 36 ES checkpoints scored exactly 25% with zero correct reactions to a change in the requested value. A constant valid answer also scores 25%.

**Recommendation.** Establish a trained control for order-independent retrieval before increasing the search budget. The present experiments can detect a positional shortcut. They have yet to establish a reliable way to solve the corrected task with this model.

![Only the fully trained Character Selection reference clears the dotted cutoff on three banks. All retrieval scores stay below the cutoff.](results/phase7-4/final-y/heldout-confirmation.png)

The blue line follows the same publicly top-ranked search finalist across all seven conditions for each task. The other lines follow the three trained controls. [Scores by model and condition](results/phase7-4/final-y/heldout-by-bank.csv)

## How to read the evidence

These answers follow [handoff §48](phase-7.4-handoff.md#48-abschlussbericht). **Observed** means measured under the cited protocol. **Plausible** marks an interpretation. **Open** marks a question the measurements cannot settle. The [methodology](phase-7.4-methodology.md#literature-and-transfer) distinguishes published methods from adaptations to this 108,288-parameter byte transformer.

[Experiment Y](phase-7.4-final-plan.md) paired eight search methods on two tasks, three parameter masks and six untrained starts. The 288 runs produced [576 public checkpoints](results/phase7-4/final-y/by-run.csv). The two cumulative budgets were 98,256 and 239,136 logical logits, including validation. All comparisons used canonical Q8 exports. Only the main budget supplied finalists. The [work records](results/phase7-4/final-y/summary.json) separate logical cost, actual computation, time and memory.

## 1. Why did earlier searches struggle?

**Observed.** A fixed-position lookup scored 50% Pair Exact on balanced Retrieval and 0% when both queries had to succeed in both orders. The oracle scored 100% on both metrics. In Character Selection, moving the marked byte cut the old-position rule from 100% to 0%. Three trained references fell from 100% to 25.00–25.42%. [Controls](results/phase7-4/preflight.json) · [Position probes](phase-7.4-fitness.md#shortcut-controls) · [Scores by model](results/phase7-4/fitness-q/rankings.csv)

**Observed.** Discovery Raw Exact tied 25 of 30 gradient-free Character Selection entrants. Combined Fitness distinguished all 30 and reacted to 40 of 48 single-code edits. Raw Exact reacted to none. Two of the top three by Combined still scored at or below baseline on validation. [Objective selection](phase-7.4-fitness-plan.md) · [Eight-objective analysis](results/phase7-4/fitness-q/analysis.json)

**Plausible.** Weak candidates can gain credit by concentrating probability on valid answer bytes or exploiting layout. Exact scores often give little guidance about which edit to keep. These mechanisms can coexist. Their relative contribution to each historical failure remains open.

## 2. What do mutation size and strength change?

**Observed.** With 108 edited weights, raising the maximum step from 1 to 32 moved the median fraction of changed validation bytes from 0.78% to 11.33%. In fresh Full Model probes, the local, intermediate and jump settings changed atlas cells in 1, 23 and 57 of 72 cases respectively. The jump changed 70.90% of output bytes at the median, with 13 accuracy gains and 13 losses. Use it for exploration. Distance alone gave little information about the sign of the accuracy change. [Size and strength sweeps](phase-7.4-landscape.md#local-landscapes-and-screening) · [Controlled comparisons](phase-7.4-landscape.md#absolute-relative-and-norm-matched-confirmation) · [Individual edits](results/phase7-4/landscape/observations.csv)

## 3. Can local fitness guide optimization?

**Observed.** Across gradient-free parents, 577 screening edits improved Combined Fitness. Validation accuracy rose for 88, fell for 29 and stayed fixed for 460. In a separate experiment, resetting the trained output head destroyed performance. Hill Climbing and Standard Evolution each restored all four moderately damaged starts to at least 95% within 24,000 discovery logits. Random Search recovered two of four severe starts. [Local distributions](results/phase7-4/landscape/summary.json) · [Damage](results/phase7-4/recovery/damage-by-seed.csv) · [Recovery](results/phase7-4/recovery/recovery-by-seed.csv)

**Plausible.** The trained representation and the restricted 260-coordinate repair mask make some local repairs tractable. **Open.** Whether any comparable path exists from untrained weights. Recovery starts carry trained information.

## 4. How does Q8 affect optimization?

**Observed.** Projecting the center at the smallest pilot dose erased all 66,560 proposed head edits and all 2,080 recovery edits. At the selected doses every main center changed Q8 address at every iteration. Final FP32 and Q8 incumbent accuracy agreed in all U/V main runs. The 18 trained Retrieval checkpoints already missed the 95% order-invariant validation criterion in FP32. Rounding can stop small steps and cannot account for the whole failure. [Tensor measurements](results/phase7-4/es-transformer/tensor-quantization.csv) · [Precision comparison](phase-7.4-es-transformer.md#what-quantization-changed) · [Reference counts](results/phase7-4/references/by-seed.csv)

## 5. Can ES beat earlier methods?

**Observed.** NumPy reproduced all 3,840 control updates bit for bit. On Full Model Character Selection each ES mode beat Standard Evolution by more than ten percentage points on all six starts at both budgets. The mean advantage was 24.91 points at the main budget and 22.54 at the extended budget. The 25% plateau and zero relevant-value reaction held for all three modes. All six paired Full Model Retrieval differences were zero at both budgets. No method reached the validation target, so time to target is censored. [Numerical verification](results/phase7-4/es-controls/verification.json) · [Paired contrasts](results/phase7-4/final-y/registered-differences.csv) · [Public results](results/phase7-4/final-y/by-run.csv) · [Costs](results/phase7-4/final-y/cost-to-target.csv)

**Open.** Does this advantage persist under independent replication? The six starts support descriptive comparisons. The [registered method test](phase-7.4-benchmark.md#method-decisions) requires 17 practical wins in 18 fresh independent pairs. Latent Q8 won three of eight [separate trained recovery pairs](results/phase7-4/final-y/recovery-comparison.csv).

## 6. Are low-dimensional representations useful?

**Observed.** A supervised four-class readout on 32 principal components of three untrained models reached a median 56.1% on new tags and 43.0% after a position shift. The original 256-byte heads had a new-tag median of 0%. In trained models, removing four leading components reduced median accuracy to 25%. Removing four high-variance neurons left it at 100%. These are useful diagnostics. [Readouts](results/phase7-4/subspace-w/activation-readouts.csv) · [Native heads](results/phase7-4/subspace-w/activation-native-head.csv) · [Interventions](results/phase7-4/subspace-w/activation-interventions.csv)

**Observed.** None of eight reduced parameter searches outperformed full-space ES at 22,272 logits. No reduced export exceeded 25%. The [pilot criterion](phase-7.4-subspace-plan.md#parameter-space) therefore excluded low-dimensional ES from Y. Its reserved contrast remains unused. [All 54 runs](results/phase7-4/subspace-w/parameter-by-seed.csv)

## 7. Why did MAP-Elites cover fewer behaviors?

**Observed.** Original local edits changed cell in a median 3.25% of cases. The lowest reaction bin contained 1,199 of 1,200 independent Character Selection draws. Replacing half of post-initialization proposals with fresh draws recovered 2.58 of the 2.92 missing cells per run. In that arm, newcomers found 37 new cells and local edits found three. Random Search still won all twelve original comparisons on a finer 20 × 20 grid. [Paired interventions](results/phase7-4/atlas-x/summary.json) · [Operator contributions](results/phase7-4/atlas-x/operators.csv) · [Alternative grids](results/phase7-4/atlas-x/passive-atlases.csv)

**Plausible.** Concentrated descriptors and similar local offspring limit exploration. Global draws directly narrowed the measured gap. Coverage and task success remain separate endpoints.

## 8. Which models did best on independent data?

**Observed.** The [frozen deck](results/phase7-4/final-y/finalists.json) contains 48 search slots and eight controls, with 27 distinct addresses per task. The [freeze commit](https://github.com/Gerafftes/Library-of-Minds/commit/c2f01b93cadfb7feb340da0bccf703e7827d62a7) precedes the [first recorded access](results/phase7-4/final-y/exposure.json). Duplicate slots still count in the correction. Each bank used 1,024 tags. The one-sided lower bound had to exceed baseline by ten points under the [414-test rule](phase-7.4-benchmark.md#confirmation-and-sample-size).

The baselines were 1/4 for Character Selection and 1/12 for Retrieval. With the 6.64-point uncertainty allowance, the observed rates had to exceed about 41.64% raw exact and 24.97% order-invariant exact respectively.

| Cohort | Strongest individual observation | Qualifying slot–bank decisions |
| --- | --- | ---: |
| Character Selection search | Output-only FP32 ES exported as Q8, 25.61% on changed order | 0/168 |
| Retrieval search | Full Model MAP-Elites with 50% newcomers, 0.293% on fresh base tags | 0/168 |
| Character Selection controls | Full Training, 100% on base and delimiters and 50% on new input symbols | 3/28 |
| Retrieval controls | Trained Output-only, 1.12% on changed delimiters | 0/28 |

The maxima describe individual banks. No search method qualified, and no single slot passed all seven banks. The fully trained Character Selection reference scored 25% on new wording and changed order and 0% on both output recodings. [All 392 decisions](results/phase7-4/final-y/heldout-by-bank.csv) · [All 56 outcomes](results/phase7-4/final-y/heldout-by-model.csv) · [Paired tag differences](results/phase7-4/final-y/heldout-paired-tags.csv)

## 9. Which hypotheses survived?

| Status in the tested setting | Finding and limit |
| --- | --- |
| Supported | [Position controls](phase-7.4-benchmark.md#preflight-controls) expose shortcuts. [Q8 projection](results/phase7-4/es-transformer/summary.json) can erase small updates. [Newcomers](phase-7.4-atlas.md#hypotheses-from-29) improve coverage. |
| Refuted for the specified contrasts | [Grid refinement](phase-7.4-atlas.md#atlas-sensitivity) alone did not remove the MAP-Elites deficit. The [tested parameter bases](results/phase7-4/subspace-w/parameter-summary.json) missed the improvement criterion. |
| No demonstrated method advantage | [Frozen Core](results/phase7-4/final-y/registered-differences.csv) recorded zero practical wins over Full Model in the registered quality contrast. The six development pairs leave the broader method question open. |
| Plausible | The combination of tied exact scores, shortcuts and locally similar proposals explains part of the difficulty. [Fitness counterexamples](phase-7.4-fitness.md#comparisons) and [local probes](phase-7.4-landscape.md#local-landscapes-and-screening) isolate pieces of this explanation. |
| Open | A reliable order-independent [trained reference](phase-7.4-references.md#result), transfer from diagnostic readouts to the native byte head, and a generalizable advantage from untrained search. The negative runs leave architectural feasibility unresolved. |

## 10. What should Phase 7.5 test?

**Research question.** Can a supervised reference on this same transformer learn balanced two-key retrieval after marked-value selection while retaining its selection accuracy after Q8 export? This tests whether the desired behavior can be demonstrated before asking how to find it by search.

**Start criterion for the control study.** Reproduce the [public preflight](results/phase7-4/preflight.json) and rescore the [archived reference predictions](results/phase7-4/references/summary.json). Require 100% order-invariant exact for the oracle and 0% for the fixed-position rule. Verify that none of the 18 trained checkpoints reached 95% in either precision. Freeze the training schedule, seeds, matched retrieval-only comparator, fresh banks and decision rule before fitting. Stop at a failed control or split check. The public results reproduced during release preparation. The new protocol and data belong to Phase 7.5.

**Decision after the control.** Use the [existing two-stage gate](phase-7.4-benchmark.md#method-decisions). On fresh tags, the same frozen Q8 reference must achieve an order-invariant retrieval lower bound above 1/12 + 0.10 and keep Character Selection within ten percentage points of its pre-retrieval validation score. Report FP32 and Q8 for each seed. Keep the [six-seed 95% reliability criterion](phase-7.4-references.md#frozen-protocol) separate. If the control fails, investigate which query and order changes break it. A pass would justify designing a later curriculum experiment. Reserve fresh confirmation data for every revised method.

## Research Lab and scope

The existing [Behavioral Atlas](behavioral-atlas.md) already supports inspecting coverage and individual models. The useful new native comparisons require matched batches or supervised probes. No additional browser task has demonstrated a benefit from an interactive control. The [§41 proposals](phase-7.4-handoff.md#41-erweiterung-des-research-lab) stay deferred. The release preserves the existing Rust/WASM interface and parity tests. [Section 46](phase-7.4-handoff.md#46-abgrenzung) leaves Curriculum Search, larger models, general language abilities, distributed search, a public catalog and large GPU infrastructure for later work.

## Acceptance evidence

Each row follows one item in [handoff §45](phase-7.4-handoff.md#45-definition-of-done), in order. A completed experiment can have a negative outcome.

| §45 | Completed work | Result | Verification |
| ---: | --- | --- | --- |
| 1 | Benchmark and fitness diagnosis | [Q rankings](results/phase7-4/fitness-q/rankings.csv) | [Frozen choice rule](phase-7.4-fitness-plan.md#analysis-and-decision) |
| 2 | Position-dependent strategies | [Probe results](phase-7.4-fitness.md#shortcut-controls) | [Preflight counts](results/phase7-4/preflight.json) |
| 3 | Local landscapes for six cohorts | [Distributions](results/phase7-4/landscape/neighborhood-distributions.png) | [5,424 perturbations](results/phase7-4/landscape/observations.csv) |
| 4 | Mutation size and strength | [Matched scales](phase-7.4-landscape.md#absolute-relative-and-norm-matched-confirmation) | [Distances and residuals](results/phase7-4/landscape/summary.json) |
| 5 | Reverse search and recovery | [Loss and recovery](phase-7.4-recovery.md) | [Starts and masks](results/phase7-4/recovery/starts.json) · [Replay](../tests/reference/recovery_t.py) |
| 6 | ES update correctness | [Five variants](phase-7.4-es.md#control-results) | [NumPy verifier](../tests/reference/es_controls.py) · [Bit comparisons](results/phase7-4/es-controls/verification.json) |
| 7 | FP32 and Q8 optimization | [Paired curves](results/phase7-4/es-transformer/curves.csv) | [Quantization audit](../tests/reference/es_transformer_report.py) |
| 8 | Internal representations and parameter search | [W results](phase-7.4-subspace.md) | [Native interventions](results/phase7-4/subspace-w/activation-interventions.csv) · [Address reconstruction](../tests/reference/subspace_w_parameters.py) |
| 9 | MAP-Elites coverage mechanisms | [X contrasts](phase-7.4-atlas.md#hypotheses-from-29) | [Candidate audit](../tests/reference/atlas_x_audit.py) |
| 10 | Matched search comparison | [Paired differences](results/phase7-4/final-y/paired-by-seed.csv) | [Fitted budgets](phase-7.4-final-plan.md#fit-the-budgets) · [Run audit](../tests/reference/final_y_audit.py) |
| 11 | Independent generalization | [Bank decisions](results/phase7-4/final-y/heldout-by-bank.csv) | [Commitments](results/phase7-4/held-out-sha256.json) · [Receipt](results/phase7-4/final-y/exposure.json) |
| 12 | Reproducible archives | [Published assets](https://github.com/Gerafftes/Library-of-Minds/releases/tag/phase-7.4) | [SHA-256](results/phase7-4/SHA256SUMS) · [Replay](phase-7.4-reproduction.md) |
| 13 | Automated tests | [Check results for the tagged commit](https://api.github.com/repos/Gerafftes/Library-of-Minds/commits/phase-7.4/check-runs) | [Workflow](../.github/workflows/browser.yml) · [Evidence checks](../tests/check_phase74.py) |
| 14 | Recommendation for Phase 7.5 | [Question and start criterion](#10-what-should-phase-75-test) | [Decision rules](phase-7.4-benchmark.md#method-decisions) · [Reference data](results/phase7-4/references/by-seed.csv) |
