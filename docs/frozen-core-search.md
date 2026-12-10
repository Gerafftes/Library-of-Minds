# Phase 7.2 frozen-core search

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
