# Phase 7.2 frozen-core search

Frozen Core did not improve the search at the budgets tested here. The strongest searched finalists reached 18.75% exact on fresh character prompts and 0.13% pair exact on fresh retrieval prompts. Trained Frozen Core references reached median scores of 100% on both. The Output-only cache sped up inference. It did not change the search results.

## Search protocol

Phase 7.1 found trained Q8 models that solve both tasks. Phase 7.2 starts from untrained weights. It tests how much the mutation scope changes the search. [Phase 7.1 results](frozen-core-reproduction.md) · [John's experiments](https://discuss.huggingface.co/t/library-of-minds-a-library-of-babel-for-untrained-transformers/193117/3)

Each pair starts at the same seed model after canonical Q8 conversion. The transformer and the `babel-q8-v1` address format are those of Phase 7.1. The mask comes from the canonical tensor catalogue. The engine records its version and the SHA-256 of every frozen tensor. It checks all candidates against the root. This includes random proposals and immigrants.

| Scope | Mutable tensors | Mutable parameters | Frozen parameters |
| --- | --- | ---: | ---: |
| Full Model | All | 108,288 | 0 |
| Frozen Core | Token and position embeddings, byte-head weight and bias | 41,216 | 67,072 |
| Output-only | Byte-head weight and bias | 16,640 | 91,648 |

Standard evolution uses eight slots, two parents, one elite and one immigrant per generation. Each group uses strength 8 in signed Q8 units. The absolute condition edits 17 unique coordinates. The relative condition edits 0.1% of the mutable scope, rounded to the nearest integer. This gives 108, 41 and 17 edits for the three scopes. The engine records actual signed changes after clipping.

Random search and immigrants draw uniform codes. They project those codes onto the root's mutable coordinates. The random baseline uses both conditions' shared root and budget. Its independent draws have no mutation size. The archive reports sample distances separately from parent-to-child changes.

Each candidate costs 48 logical logit calls. Character selection uses 12 tags and four targets per tag. Two-key retrieval uses two tags. Each tag covers all 12 ordered pairs and both queries. The engine skips repeat addresses and reuses elite scores. Output-only can cache the vector before the byte head for each prompt. Logical logit calls still count every readout. We count Transformer calls, readouts and processed prompt tokens separately.

## Scoring and fitness

Raw exact uses greedy decoding over all 256 bytes. Retrieval pair exact counts a pair only when both queries are correct. A first-value predictor gets 50% raw exact and 0% pair exact on the base bank.

Answer mass sums the softmax probabilities in the answer alphabet. Conditional accuracy counts correct restricted argmax decisions. Conditional target probability divides target probability by answer mass. The engine computes the log probabilities with separate normalizers for the full vocabulary and the answer alphabet. Restricted argmax is a diagnostic. It does not choose the raw output.

We measure input sensitivity with matched prompts. The result records raw output changes, correct reactions and mean total variation across all 256 probabilities. A reaction is correct when both answers match their targets. For distractor changes that requires the correct answer to stay the same. For query or relevant-value changes it requires the answer to follow the new target. For character selection, the tag plays the role of distractor. We also record the entropy of the argmax histogram and its dominant byte rate. Mean softmax entropy is a separate metric.

`frozen-core-fitness-v1` defines six objectives. Likelihood is the mean log probability of the target over all bytes. Answer mass uses mean log mass. Conditional target uses the mean conditional probability. Pair exact uses the fraction of correct retrieval pairs. Sensitivity averages the correct-reaction rates across the discovery probe types. Combined fitness uses the following fixed weights. All logs are natural.

```text
0.35 × mean log answer mass
+ 0.65 × mean log conditional target probability
+ 0.20 × mean correct-reaction rate
+ 0.20 × pair exact (retrieval only)
```

We track the first budget at which the discovery winner crosses each threshold. The thresholds are 0.50 for answer mass and conditional accuracy, and 0.25 for correct sensitivity. Character exact uses 0.50 and 0.75. Retrieval pair exact uses 0.25 and 0.50. The order of these crossings tests the proposed stages. Each reported test bank is scored after winner selection.

## Study design

The pilot requests 1,000 calls and fits 960. It runs each task, scope and mutation-size condition at seed 226. It also compares cached and full inference for Output-only. The pilot informs the budgets. It does not select winners or weights for the main runs.

The main plan requests 1,000, 10,000, 100,000 and 240,000 calls. The actual cutoffs are 960, 9,984, 99,984 and 240,000. The pilot measured roughly 4,500 to 7,800 calls/s on one M4 thread without the cache. Storing the lineage for an entire million-call run would exceed the 64 MiB archive budget at the full-model relative mutation size. The large tier fits that scope as well. The smaller three tiers use all six cores. The large tier uses the first two cores, 226 and 7.

Initial seeds are `226`, `7`, `73`, `733`, `7333` and `73333`. Discovery uses seed `7211`. Search uses `72001`. The second run per core uses search seed `72002`. Root seeds and search seeds are separate.

| Experiment | Comparison |
| --- | --- |
| I | Three mutation scopes under both size conditions. Each scope also runs independent random search. |
| J | Frozen Core with 17 edits. Compare likelihood and combined fitness at the same seeds and budgets. |
| K | Two independent search streams per Frozen Core, with likelihood and 17 edits. Compare the six cores at the common middle cutoff. |
| L | One discovery finalist per task, scope and I/J group at the middle cutoff. Use primary discovery accuracy first, then fitness, then lowest model ID. |

## Independent tests

The task generator reserves separate tag ranges for discovery, validation and held-out tests. All tests use 64 tags and the preregistered seed `7281`. Phase 7.1 used different tags. Validation uses the base format. Held-out tests use fresh tags and matched changes to delimiters, positions and symbols. For retrieval, the position test swaps the two records. For character selection, it swaps the target value with the first tag character.

The input-only test maps `WXYZ` to `ABCD`. The output-only coding test maps `ABCD` to `WXYZ` with the same prompts as the fresh base. The joint test uses `WXYZ` at both interfaces. Constant, random, fixed-position and first-value controls share each bank. We report simultaneous Hoeffding intervals on the primary metric, with one observation per tag and a Bonferroni correction across the planned model and bank comparisons.

The study freezes all finalist addresses before opening the test banks. The Phase 7.1 trained Full Training, Frozen Core and Output-only models enter only this assessment as a separate comparison. They use the same test banks as their evolutionary counterparts. Their address IDs and training records are part of the assessment provenance.

## I. Search scopes

The 132 main runs used 18,798,528 logical logit calls. They evaluated 391,636 candidates, with duplicate addresses skipped within each run. Each table gives the median discovery score of the selected model at that budget. The first three columns cover six cores. The last covers two. The same search seed across cores lets the Full Model runs reuse the same random proposal stream. These are paired descriptive results. [Per-seed discovery data](results/phase7-2/discovery-by-seed.csv)

### Character selection exact (%)

| Scope | Search | 960 | 9,984 | 99,984 | 240,000 |
| --- | --- | ---: | ---: | ---: | ---: |
| Full Model | Absolute | 0 | 0 | 14.58 | 22.92 |
| Full Model | Relative | 0 | 0 | 25.00 | 66.67 |
| Full Model | Random | 0 | 0 | 12.50 | 0 |
| Frozen Core | Absolute | 0 | 0 | 5.21 | 7.29 |
| Frozen Core | Relative | 0 | 0 | 1.04 | 2.08 |
| Frozen Core | Random | 0 | 2.08 | 4.17 | 1.04 |
| Output-only | Absolute | 0 | 2.08 | 4.17 | 4.17 |
| Output-only | Relative | 0 | 2.08 | 4.17 | 4.17 |
| Output-only | Random | 0 | 2.08 | 8.33 | 11.46 |

### Retrieval pair exact (%)

| Scope | Search | 960 | 9,984 | 99,984 | 240,000 |
| --- | --- | ---: | ---: | ---: | ---: |
| Full Model | Absolute | 0 | 0 | 0 | 0 |
| Full Model | Relative | 0 | 0 | 0 | 20.83 |
| Full Model | Random | 0 | 0 | 0 | 0 |
| Frozen Core | Absolute | 0 | 0 | 0 | 0 |
| Frozen Core | Relative | 0 | 0 | 0 | 0 |
| Frozen Core | Random | 0 | 0 | 0 | 0 |
| Output-only | Absolute | 0 | 0 | 0 | 0 |
| Output-only | Relative | 0 | 0 | 0 | 0 |
| Output-only | Random | 0 | 0 | 0 | 0 |

At 99,984 calls, Frozen Core reached up to 27.08% character exact and 4.17% retrieval pair exact on one or more seeds. Output-only's best pair score was zero. Its median single-query accuracy with 17 edits was 11.46%.

Full Model scored highest on discovery with 108 edits at the large cutoff. Its two character scores span 60.42% to 72.92%. Both retrieval runs reached 20.83% pair exact. With 17 edits, the medians were 22.92% and 0%. The edit count matters in this comparison. With 17 edits, the median realized change per edited code was about 4.47 Q8 units across the scopes at the middle cutoff.

Only the two large-budget Full Model relative runs reached 50% discovery character exact. Seed 226 first reached it at 140,640 calls. Seed 7 first reached it at 222,624. Seed 226 briefly crossed 75% at 239,712 calls. The search ranks by likelihood, so exact match can fall when the winner changes. No run reached 25% retrieval pair exact. Random search selected by likelihood as well. This accounts for some falling exact-match scores at later cutoffs.

## J. Fitness comparison

These are six-seed medians at 99,984 calls. The Frozen Core mask, 17 edits, starting addresses and search seeds are paired. Primary accuracy is character exact or retrieval pair exact. All values are percentages.

| Task | Fitness | Primary accuracy | Answer mass | Conditional accuracy | Conditional target probability | Correct reactions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Character | Likelihood | 5.21 | 10.36 | 25.00 | 24.96 | 0 |
| Character | Combined | 0 | 2.77 | 33.33 | 27.90 | 0 |
| Retrieval | Likelihood | 0 | 15.00 | 26.04 | 25.70 | 3.13 |
| Retrieval | Combined | 0 | 3.83 | 26.04 | 25.69 | 0 |

Combined fitness improves choice within the answer alphabet on the character task. Its raw winners score lower. It gives no gain in retrieval pair exact. None of the matched J runs crossed the planned stages by the middle cutoff. Across all runs, three retrieval winners reached 50% answer mass. None reached 25% pair exact. Those results do not support a fixed order of the proposed stages. [Per-seed diagnostics](results/phase7-2/discovery-by-seed.csv)

## K. Random cores

Both search streams use Frozen Core with 17 edits and likelihood. The columns give discovery scores at 99,984 calls. Scores are in percent.

| Core seed | Character exact, 72001 | Character exact, 72002 | Retrieval pair exact, 72001 | Retrieval pair exact, 72002 |
| --- | ---: | ---: | ---: | ---: |
| 226 | 0 | 20.83 | 0 | 0 |
| 7 | 0 | 0 | 0 | 0 |
| 73 | 27.08 | 0 | 0 | 0 |
| 733 | 2.08 | 2.08 | 0 | 0 |
| 7333 | 8.33 | 8.33 | 0 | 0 |
| 73333 | 8.33 | 0 | 4.17 | 0 |

The first character stream has a median of 5.21% and spans 0% to 27.08%. The second has a median of 1.04% and spans 0% to 20.83%. Median retrieval pair exact is zero for both. The first stream spans 0% to 4.17%. The second is zero at all cores. Seed 73's character result and seed 73333's retrieval result did not repeat.

Decoded projection RMS ranges from 0.10011 to 0.10083 across the six roots. Its Pearson correlation with the mean of the two discovery scores is -0.54 for character and -0.05 for retrieval. Six cores and one weight statistic give a descriptive comparison. The raw per-tensor distributions are in `finalists/cores.json`.

## L. Independent results

The selection manifest froze 20 search finalists at the middle cutoff. It also lists 36 Phase 7.1 trained references for comparison. Each model ran on seven banks. The correction covers all 392 comparisons. The search columns give the maximum observed within the ten frozen finalists for each task. The trained columns give medians across six seeds. [Per-model assessment data](results/phase7-2/independent-assessment.csv)

### Character selection exact (%)

| Bank | Search maximum | Trained Full | Trained Frozen Core | Trained Output-only |
| --- | ---: | ---: | ---: | ---: |
| Validation | 18.75 | 100 | 100 | 83.01 |
| Fresh tags | 18.75 | 100 | 100 | 88.67 |
| Delimiters | 14.45 | 100 | 100 | 62.89 |
| Position | 19.14 | 50.00 | 75.00 | 73.24 |
| New input symbols | 14.84 | 27.15 | 30.08 | 26.76 |
| New output code | 0 | 0 | 0 | 0 |
| Both symbol changes | 0.39 | 0 | 0 | 0 |

### Retrieval pair exact (%)

| Bank | Search maximum | Trained Full | Trained Frozen Core | Trained Output-only |
| --- | ---: | ---: | ---: | ---: |
| Validation | 0.39 | 100 | 100 | 3.32 |
| Fresh tags | 0.13 | 100 | 100 | 3.06 |
| Delimiters | 0.26 | 100 | 99.67 | 3.39 |
| Record order | 0.39 | 0 | 0 | 1.24 |
| New input symbols | 0.91 | 7.88 | 4.04 | 0.85 |
| New output code | 0 | 0 | 0 | 0 |
| Both symbol changes | 0 | 0 | 0 | 0 |

The strongest fresh character finalist scored 48 of 256 against a constant baseline of 64. Its simultaneous 95% interval is 0% to 46.22%. The strongest fresh retrieval finalist solved one of 768 pairs. Its interval is 0% to 27.60%. Both intervals include the task's random-answer baseline.

The positional query control solves every base retrieval pair and zero pairs after the records swap. Trained Full and Frozen Core show the same loss of pair accuracy under that change. Input recoding and output recoding have different effects. Trained Frozen Core reaches 4.04% median pair exact with `WXYZ` inputs and `ABCD` targets. Its pair exact is zero with `ABCD` inputs and `WXYZ` targets.

## Runtime and checks

The main study took 921.74 seconds with four native workers on an Apple M4 with 16 GB of RAM. Each archive records logical calls, processed tokens, proposal time and accounted memory. The largest accounted peak was 42.22 MiB per run. A single-worker replay of the large Full Model relative retrieval trial peaked at 16.64 MiB RSS. Its four milestone models and scores matched the study.

For retrieval, the native Output-only pilot took 0.0216 s with the cache and 0.1940 s with the full forward pass. Character selection took 0.0182 s and 0.1146 s. The paired searches kept the same candidates and scores. Native tests compare all 256 logit bits on mutated heads.

In a 9,984-call Node/WASM retrieval run, the cache reduced Transformer calls from 9,984 to 48. Both runs performed 9,984 readouts and picked the same winner. The measured times were 6.189 s for full inference and 0.327 s with the cache. This is one paired measurement. The `rust-anything` and `fast-anything` profiles found little work in the JavaScript wrapper. The search and readout already run in Rust/WASM.

The Python fixture checks answer mass, conditional accuracy, conditional probability and controlled reactions. Native and WASM results match in 12 search and assessment cases. The archive verifier checks every mutation's scope and strength, all milestone budgets and the frozen model IDs. The Phase 7.1 regression matches 215,040 Q8 logit rows bit for bit and all 720 FP32 probes exactly. [Runtime verification](results/phase7-2/runtime-verification.json)

## Phase 7.3

Use the trained Q8 models as positive controls. Their behavior shows what the architecture can represent. Keep the evolutionary runs comparable by reporting logical calls and wall time separately. Measure pair exact and shuffled record order when assigning models to behavior groups. The current search favored likelihood and sometimes reached high answer mass with few correct reactions. These metrics describe different behaviors.

## Archives

The search ZIPs contain the full trial archives and budgets. The assessment ZIP contains each selected `.babel` address, the frozen selection, raw predictions, diagnostics and the pilot. Extract the three ZIPs into one directory to run the verifier. [Phase 7.2 release](https://github.com/Gerafftes/Library-of-Minds/releases/tag/phase-7.2) · [SHA-256 sums](results/phase7-2/SHA256SUMS)

## Reproduce

Build the release executable from a Git checkout. Extract both Phase 7.1 archives into `phase71_refs`. The `freeze` command checks each trained address against the Phase 7.1 summary. It writes the selection manifest and every complete address before assessment starts. [Phase 7.1 archives](https://github.com/Gerafftes/Library-of-Minds/releases/tag/phase-7.1)

```sh
cargo build --locked --release --manifest-path crates/mind-engine/Cargo.toml --example frozen_core_search_study
study=crates/mind-engine/target/release/examples/frozen_core_search_study
study_path=/tmp/minds-phase72
phase71_refs=/tmp/minds-phase71
study_runtime="$(rustc --version) on $(uname -sm)"
"$study" pilot "$study_path-pilot" "$study_runtime"
"$study" plan "$study_path" 1000,10000,100000,240000 "$study_runtime"
"$study" run "$study_path" 4
"$study" freeze "$study_path" "$phase71_refs"
"$study" assess "$study_path"
python3 tests/check_frozen_core_search.py "$study_path" --tables "$study_path-tables"
```

In Research Lab, open **Frozen Core Search**. Choose the scope, benchmark and seeds. Start a single run or compare all three scopes across the core seeds. Pause before exporting a checkpoint. To test a single winner, use **Test frozen winner**. The winner opens in Complete Babel or exports as a full hex address.

```sh
python3 tests/reference/generate_answer_metrics.py --check
cargo test --locked --release --manifest-path crates/mind-engine/Cargo.toml --test frozen_core_search
sh scripts/build-wasm.sh
cargo run --locked --quiet --release --manifest-path crates/mind-engine/Cargo.toml --example frozen_core_search_study -- parity | node tests/wasm-frozen-core-search-parity.mjs
```
