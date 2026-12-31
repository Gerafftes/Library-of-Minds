# Phase 7.5 · Does selection training help two-key retrieval?

**No jointly successful reference in six paired starts.** Every A model selected the marked byte correctly on all 4,096 fresh prompts before retrieval training, in FP32 and Q8. Afterwards, even the strongest A model retained only 75% accuracy. Neither A nor the retrieval-only comparator B solved a single complete retrieval group at any seed in either precision.

**Decision.** The [two-stage prerequisite](https://github.com/Gerafftes/Library-of-Minds/blob/phase-7.4/docs/phase-7.4-benchmark.md#method-decisions) for the [proposed curriculum search](phase-7.5-curriculum-plan.md) remains unmet. The failure appears before quantization. Establish query-dependent responses with a supervised control before considering search. This experiment leaves the feasibility of other training procedures on the same architecture open.

[Frozen protocol](phase-7.5-reference-plan.md) · [Control evidence](results/phase7-5/reference/preflight.json) · [Checkpoint manifest](results/phase7-5/reference/frozen-cohort.json) · [All scores](results/phase7-5/reference/by-seed.csv) · [Reproduction](#reproduce-the-experiment)

## What was held constant

The study starts at [phase-7.4](https://github.com/Gerafftes/Library-of-Minds/tree/phase-7.4). Each seed supplied identical untrained FP32 weights to both paths. Both used all 108,288 parameters, the original byte head, AdamW at 0.003, batch size 64 and 1,600 updates. A spent the first 600 updates on selection. B used retrieval throughout. The last 1,000 retrieval minibatches were identical within each pair. The optimizer kept its moments across the switch. The comparison fixes total updates and examples. B received 600 additional retrieval updates, and retrieval prompts are longer.

The [preflight](results/phase7-5/reference/preflight.json) reproduced the [7.4 public report](results/phase7-4/preflight.json) byte for byte. The oracle solved 12,288/12,288 validation groups and the position rule solved 0/12,288. Rescoring all 96 archived prediction arrays matched the original metrics. Of the 18 trained checkpoints, none reached 95% in either precision. The best counts were 212/12,288 in FP32 and 145/12,288 in Q8. The historical hashes matched at all three available A-before checkpoints and all six B step-1,000 checks.

| Event | Git evidence or receipt |
| --- | --- |
| Plan, code and tag reservations before training | `7bcebe1d507502936b8c90ac5e7607869b1da4b3` |
| Assessment and analysis code | `372309072cd1e3f5b1cfe62d5bb239441fc3fb95` |
| All 18 FP32 checkpoints and 18 distinct Q8 addresses frozen | `ff219cc1d0b27846577f7e50b3ed6517a3a15117` at 00:11:58 UTC on 26 December 2026 |
| First generation of fresh test prompts | [Exposure receipt](results/phase7-5/reference/exposure.json) at 00:12:05 UTC on 26 December 2026 |

The tag streams were fixed by seed and ordered ID digest before fitting. The assessor verified every committed file and reconstructed the canonical Q8 codes from each FP32 checkpoint. It then generated disjoint banks of 1,024 fresh tags each, with seeds 75201 for selection and 75202 for retrieval. The fresh oracle got every answer right on both tasks. Fixed Position again got zero complete retrieval groups. These banks test new tags in the familiar base format. The seven confidential 7.4 conditions were outside this study.

## Scores by seed and precision

**Every one of the 36 checkpoint–precision combinations had 0/12,288 order-invariant retrieval hits and a lower bound of 0%.** This includes the six selection-only checkpoints in both precisions. Each assignment requires four correct answers, covering both queries in both display orders. The one-sided tag-level Hoeffding bound with alpha 0.05/414 must exceed 18.333…%. With 1,024 tags, that requires at least 3,069 complete groups.

The first three columns after precision show A's selection accuracy before and after the switch and its loss in percentage points. B final shows selection after direct retrieval training. Linked Q8 scores open the complete `.babel` files. The last two columns give the diagnostic single-query rates over 49,152 retrieval prompts per final model.

| Seed | Precision | A before | A final | A loss (pp) | B final | A raw retrieval | B raw retrieval |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 226 | FP32 | 100.00% | 49.85% | 50.15 | 25.00% | 50.000% | 50.000% |
| 226 | Q8 | [100.00%](results/phase7-5/reference/checkpoints/226-A-before.babel) | [0.00%](results/phase7-5/reference/checkpoints/226-A-final.babel) | 100.00 | [25.00%](results/phase7-5/reference/checkpoints/226-B-final.babel) | 50.000% | 50.000% |
| 7 | FP32 | 100.00% | 25.00% | 75.00 | 25.32% | 50.000% | 50.002% |
| 7 | Q8 | [100.00%](results/phase7-5/reference/checkpoints/7-A-before.babel) | [25.00%](results/phase7-5/reference/checkpoints/7-A-final.babel) | 75.00 | [25.81%](results/phase7-5/reference/checkpoints/7-B-final.babel) | 50.000% | 50.000% |
| 73 | FP32 | 100.00% | 25.00% | 75.00 | 75.00% | 50.199% | 50.000% |
| 73 | Q8 | [100.00%](results/phase7-5/reference/checkpoints/73-A-before.babel) | [25.00%](results/phase7-5/reference/checkpoints/73-A-final.babel) | 75.00 | [50.00%](results/phase7-5/reference/checkpoints/73-B-final.babel) | 48.981% | 50.000% |
| 733 | FP32 | 100.00% | 50.00% | 50.00 | 25.00% | 50.000% | 50.000% |
| 733 | Q8 | [100.00%](results/phase7-5/reference/checkpoints/733-A-before.babel) | [25.00%](results/phase7-5/reference/checkpoints/733-A-final.babel) | 75.00 | [25.00%](results/phase7-5/reference/checkpoints/733-B-final.babel) | 50.000% | 50.000% |
| 7333 | FP32 | 100.00% | 68.31% | 31.69 | 35.28% | 50.000% | 50.000% |
| 7333 | Q8 | [100.00%](results/phase7-5/reference/checkpoints/7333-A-before.babel) | [65.87%](results/phase7-5/reference/checkpoints/7333-A-final.babel) | 34.13 | [42.68%](results/phase7-5/reference/checkpoints/7333-B-final.babel) | 50.000% | 50.000% |
| 73333 | FP32 | 100.00% | 75.00% | 25.00 | 100.00% | 50.000% | 50.000% |
| 73333 | Q8 | [100.00%](results/phase7-5/reference/checkpoints/73333-A-before.babel) | [75.00%](results/phase7-5/reference/checkpoints/73333-A-final.babel) | 25.00 | [75.00%](results/phase7-5/reference/checkpoints/73333-B-final.babel) | 50.000% | 50.000% |

- **Joint decision.** A passed retrieval at 0/6 seeds and retention at 0/6 in Q8. Joint passes were 0/6. FP32 gave the same decisions. The selection criterion permits a net loss of 409 hits. The smallest observed loss was 1,024. The [within-seed comparisons](results/phase7-5/reference/paired.csv) use the identical selection prompts at both checkpoints.
- **Direct comparator.** B passed the retrieval bound at 0/6 seeds in each precision. B has no pre-retrieval selection checkpoint. Seed 73333 reached 100% selection in FP32 and 75% in Q8 despite training solely on retrieval. It solved zero complete retrieval groups.
- **Stricter reliability rule.** A and B each reached 95% order-invariant exact at 0/6 seeds in FP32 and 0/6 in Q8. Neither met the [all-six, both-precisions criterion](phase-7.4-references.md#frozen-protocol).
- **Effect of Q8.** All selection-only references kept 100% after export. Final A selection fell from a median 49.93% in FP32 to 25.00% in Q8. At seed 226, export changed final selection from 2,042/4,096 to 0/4,096. Every FP32 A model already exceeded the ten-point loss limit.

## Where retrieval broke down

Changing the queried key almost always left the predicted byte unchanged. The two values in an assignment are distinct. Repeating one of them for both queries gives exactly one correct answer. This explains how single-query accuracy can stay near 50% while the four-answer score is zero.

Each row below pools the six final checkpoints of one path and precision. Each order has 73,728 assignments, one query per key per assignment. “Same output” counts pairs with identical predictions. Pooling describes errors across the six models. The confidence bounds use each model's 1,024 tag means separately.

| Path | Precision | Record order | Query a | Query b | Both correct | Same output |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| A | FP32 | ab | 37,872 (51.367%) | 35,840 (48.611%) | 0 | 73,712 |
| A | FP32 | ba | 35,954 (48.766%) | 37,888 (51.389%) | 114 | 73,614 |
| A | Q8 | ab | 37,498 (50.860%) | 35,886 (48.674%) | 0 | 73,470 |
| A | Q8 | ba | 35,883 (48.669%) | 37,688 (51.118%) | 5 | 73,637 |
| B | FP32 | ab | 36,863 (49.999%) | 36,865 (50.001%) | 0 | 73,728 |
| B | FP32 | ba | 36,866 (50.003%) | 36,863 (49.999%) | 1 | 73,727 |
| B | Q8 | ab | 37,888 (51.389%) | 35,840 (48.611%) | 0 | 73,728 |
| B | Q8 | ba | 35,840 (48.611%) | 37,888 (51.389%) | 0 | 73,728 |

A in Q8 repeated the answer on 147,107/147,456 pairs (99.76%). All five correct query pairs came from seed 73 with order `ba`. Its `ab` count was zero. B in Q8 repeated the answer on all 147,456 pairs. The fixed-position control solved both queries in the `ab` order and failed in `ba`. The trained models already failed to follow both queries within the familiar `ab` order. [All 72 order strata, including A-before](results/phase7-5/reference/by-query-order.csv)

A concrete example from the [archived bytes](results/phase7-5/reference/assessment.zip) illustrates the distinction. For the first assignment of the first tag, the two keys map to A and B. The four targets are `ABAB`. Seed 733 in A-final Q8 produced `BBAA`. Reordering the records changed its prediction, while changing the query did not. At seed 73333, the strongest A-final Q8 selection result, all 1,024 marked A inputs produced D. The other three symbols remained correct. These are descriptive examples from the fixed panel.

## Paired estimates and verification

All six A-minus-B retrieval differences were zero in both precisions. The mean, median and descriptive 95% bootstrap interval are all zero. The shared floor limits the comparison. The table gives A-minus-B differences in final **selection** accuracy, in percentage points. Intervals enumerate all 46,656 resamples of the six paired differences.

| Precision | Mean | Median | 95% interval for the mean |
| --- | ---: | ---: | ---: |
| FP32 | +1.26 | +12.27 | −25.00 to +23.43 |
| Q8 | −4.60 | −0.40 | −16.80 to +7.60 |

The [summary](results/phase7-5/reference/summary.json) includes the decisions, intervals and native checks. All 576 sampled greedy bytes matched across PyTorch and Rust. The largest absolute logit difference was 0.00001193. On all 36 complete Q8 bank evaluations, native metrics and per-tag scores agreed with the decoded PyTorch models. The [training run](results/phase7-5/reference/training-run.json) took 285.3 seconds for 19,200 updates. The [assessment](results/phase7-5/reference/assessment-run.json) took 161.0 seconds. Times describe this execution on ARM64.

A second run from the six initializations reproduced the entire frozen manifest, all 36 model files, all three tables and the summary byte for byte. Of 148 ZIP entries, 147 matched exactly. Only the access timestamp in `exposure.json` changed. This repeat used the same six seeds and test banks and contributes no extra observations.

## Reproduce the experiment

Run the commands from the repository root in a full Git clone with the `phase-7.4` tag. The [recorded revision](https://github.com/Gerafftes/Library-of-Minds/commit/030cdfd9915e3a09b709d5376ad7d5b7b3ff894f) includes the training and checkpoint commits that the scripts verify. Use the [pinned Python environment](reference.md#regenerate-test-fixtures). The recorded run used Python 3.14.5, PyTorch 2.15.0, NumPy 2.5.5 and Rust 1.96.0 on macOS ARM64. Leave Python assertions enabled. Use a new directory for each run. These commands do not access the confidential Phase 7.4 banks.

### Verify and replay the recorded predictions

The [checksums](results/phase7-5/reference/SHA256SUMS) cover the inputs, checkpoints and outputs. The [assessment ZIP](results/phase7-5/reference/assessment.zip) contains both public banks, controls, 72 arrays of predicted bytes and their scoring and parity records. Each array follows the bank's tag and row order. The [replay](../tests/reference/paired_reference_report.py) groups the raw hits again and checks the decisions without training or model inference.

The [Phase 7.5 reference job](../.github/workflows/browser.yml) checks the full file inventory and ZIP integrity, runs the three boundary tests and compares all three regenerated tables and the summary byte for byte before Pages deployment.

```bash
set -euo pipefail
ref=docs/results/phase7-5/reference
work=$(mktemp -d)
(cd "$ref" && shasum -a 256 -c SHA256SUMS)
unzip -tq "$ref/assessment.zip"
python tests/reference/test_paired_reference.py
python tests/reference/paired_reference_report.py "$ref" "$work/replay"
for name in by-seed.csv by-query-order.csv paired.csv summary.json; do
  cmp "$ref/$name" "$work/replay/$name"
done
```

### Repeat training and score the fixed cohort

For retraining, run both command blocks in a clean checkout of the recorded revision `030cdfd9915e3a09b709d5376ad7d5b7b3ff894f`. The [trainer](https://github.com/Gerafftes/Library-of-Minds/blob/030cdfd9915e3a09b709d5376ad7d5b7b3ff894f/tests/reference/paired_reference.py) checks the engine and training sources against the original commit, then validates the training pools, initialization hashes and reserved tag IDs. The [assessor](https://github.com/Gerafftes/Library-of-Minds/blob/030cdfd9915e3a09b709d5376ad7d5b7b3ff894f/tests/reference/paired_assessment.py) requires the full cohort to match the committed bytes before opening the two banks. Keep the original plan and the same predeclared settings. Any change motivated by these outcomes requires new independent data.

```bash
cargo build --locked --release --manifest-path engine/Cargo.toml \
  --example retrieval_preflight --example retrieval_references \
  --example fitness_q --example guided_study
run="$work/repeat"
python tests/reference/paired_reference.py preflight "$run"
cmp "$ref/preflight.json" "$run/preflight.json"
python tests/reference/paired_reference.py train "$run"
cmp "$ref/frozen-cohort.json" "$run/frozen-cohort.json"
diff -qr "$ref/checkpoints" "$run/checkpoints"
python tests/reference/paired_assessment.py "$run" ff219cc1d0b27846577f7e50b3ed6517a3a15117
python tests/reference/paired_reference_report.py "$run" "$work/repeat-report"
for name in by-seed.csv by-query-order.csv paired.csv summary.json; do
  cmp "$ref/$name" "$work/repeat-report/$name"
done
python - "$ref/assessment.zip" "$run/assessment.zip" <<'PY'
import json, sys
from zipfile import ZipFile
with ZipFile(sys.argv[1]) as first, ZipFile(sys.argv[2]) as second:
    assert first.namelist() == second.namelist()
    for name in first.namelist():
        a, b = first.read(name), second.read(name)
        if name == "exposure.json":
            a, b = json.loads(a), json.loads(b)
            assert a.pop("first_access_unix_ns") < b.pop("first_access_unix_ns")
        assert a == b, name
PY
```

The recorded and repeated timings and access timestamps are run-specific. Floating-point libraries can affect exact training results on other machines. A byte mismatch stops the cohort check. A repeat on these published banks is a reproducibility check only.
