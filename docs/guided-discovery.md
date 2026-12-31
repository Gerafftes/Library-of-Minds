# Phase 6 · Guided intelligence discovery

Five trained Q8 addresses demonstrate character repetition, short copying, pattern continuation, ones-digit addition and binary logic within their trained task distributions. The adaptive search variants raised likelihood over their own starting points. Standard evolution achieved the highest discovery likelihood at 100,000 calls across five paired seeds. All 20 search finalists fell below the independent benchmark's evidence criteria.

[Download the complete D–H evidence](https://raw.githubusercontent.com/Gerafftes/Library-of-Minds/de9eed6e5ababe8afd89422c4581ac68cb1a0ee1/docs/results/phase6-guided-discovery.zip) and [open the Research Lab](https://gerafftes.github.io/Library-of-Minds/#/research). The ZIP contains the frozen designs, full model addresses, detailed mutation records, raw responses, controls, timing, browser profiles and training files. Each FG trial is a versioned Research Lab archive. H stores independent assessment work separately. [Reference training and Experiment D](reference-models.md)

## Benchmark V2 and test design

The generator has six profiles for character repetition, copying, patterns, arithmetic, logic and a combined copy-and-logic task. Each round visits every response class once. Profiles vary the prompt templates, lengths and input properties. Held-out interpolation uses the known distribution with new instances. Extrapolation changes symbols, operand ranges, syntax or structure. All prompts and complete targets fit within 128 bytes. V1 retains its eight historical families, version identifiers and Phase 5 data.

V2 assigns disjoint banks to training, discovery, validation, interpolation and extrapolation. A second independent bank keeps experiment H's three assessments distinct from D's. The study checks actual prompt bytes, including Phase 5's published prompts in the reference evaluator. Seeds permute the rounds within a bank. Published banks carry an exploratory label in the browser. A new confirmatory study needs a reserved bank with no prior exposure.

A rule-based program parses and solves the prompts as a positive control. The negative controls include the best constant, seeded guesses among suite answers, uniform byte guesses and shuffled targets. Each independent split compares actual greedy exact hits with the strongest fixed baseline and symmetric shuffled pairs. A bounded round is one observation for the Hoeffding baseline and interval. A one-sided sign test uses nontied rounds against shuffled outputs. The significance threshold is 0.01 divided by all prespecified model, task and split comparisons. Preflight rejects designs if the perfect control would fail. Reports provide the absolute gain over the stronger constant and random baseline and a marginal 95% round-level interval. Evidence of interpolation requires the validation and interpolation checks for the same frozen model. The same rule applies to validation and extrapolation for a claim about structural transfer.

## Experiment E · Weight sensitivity

The eight-round suites were sized for descriptive comparisons of the interventions. The study made 154 controlled interventions on the character reference, a uniform sample and the seed-7 adaptive evolution winner. It tested both character and copy on the discovery bank. Arms apply one-coordinate or contiguous-block changes, zero a scope, reset it to seeded architecture-aware codes or transplant a group from the trained character reference. Full blocks, tensor groups and individual tensors are available. The archive stores the parent addresses, scope, seed, changed weight count and both raw answer sets.

| Intervention on the character reference | Changed codes | Character exact, before → after |
| --- | ---: | ---: |
| Zero token embeddings | 16,079 | 100% → 25% |
| Zero position embeddings | 8,031 | 100% → 100% |
| Zero attention projection weights | 32,371 | 100% → 25% |
| Zero feedforward weights | 32,382 | 100% → 100% |
| Zero LayerNorm scales | 320 | 100% → 25% |
| Zero all biases | 1,302 | 100% → 100% |
| Zero output head | 16,382 | 100% → 0% |
| Zero block 0 | 33,005 | 100% → 21.9% |
| Zero block 1 | 32,986 | 100% → 100% |

Transplanting the reference head into the uniform sample moved character exact from 0% to 21.9% on 32 discovery tasks. The same transplant into the evolutionary winner moved it from 15.6% to 0%. These interventions describe the specified addresses and task suite. The native run took 3.1 seconds.

## Experiments F and G · Adaptive search and compute

Random, standard evolution, adaptive hill climbing and adaptive evolution shared eight balanced character discovery rounds at seed 6301, the uniform sampler and paired seeds 7, 73, 733, 7333 and 73333. Population methods used eight slots, two parents, one elite and 12.5% newcomers. The pilot took 139–154 ms per arm for 992 native calls. We rounded budget cutoffs to complete 32-call candidates. A single pass per arm produced all four checkpoints.

Each table entry is median best natural log probability per target byte across five seeds. The last column also shows the full seed range. Larger values mean a higher probability on discovery targets.

| Method | 96 calls | 992 calls | 9,984 calls | 100,000 calls and range |
| --- | ---: | ---: | ---: | --- |
| Random | −8.29 | −6.24 | −5.68 | −5.26 [−5.67, −4.63] |
| Standard evolution | −8.29 | −7.30 | −6.19 | −3.17 [−4.26, −3.05] |
| Adaptive hill | −8.66 | −8.60 | −8.45 | −8.24 [−9.96, −6.58] |
| Adaptive evolution | −8.29 | −7.34 | −6.32 | −5.72 [−6.12, −5.26] |

At 100,000 calls median discovery exact was 3.1% for random, 28.1% for standard evolution, 0% for adaptive hill and 6.3% for adaptive evolution. Standard evolution beat the random arm by discovery likelihood on all five paired seeds at the final cutoff. This comparison uses one task family, 32 discovery prompts and one initializer. Operator-specific improvement rates pool trials with different parents and step sizes. In adaptive evolution, 1,662 of 4,220 coordinate proposals, 1,863 of 4,454 scattered proposals and 2,266 of 4,686 block proposals improved on their own parent. Adaptive hill and adaptive evolution both fell below the median random discovery likelihood at the final cutoff.

Each final arm evaluated 3,125 unique models, scored 100,000 target bytes and processed 775,000 prompt bytes in 100,000 logit calls. The engine reuses scores for elites and rejects already evaluated addresses. Work records include cache hits, actual token forwards, proposal microseconds, active time and accounted memory. Across the four arms, the median active time per trial was 14.3–14.7 seconds. The one-process native study used 12.0 MiB peak RSS and finished in 364.5 seconds of wall time including startup and archive writes. Independent testing and reference training have separate counters. For multi-byte tasks, the accounting includes both the raw greedy and teacher-forced streams. Each stream reuses its own KV cache and prefill.

## Experiment H · Generalization

The frozen design names all 20 final discovery winners before testing. Each finalist received 256 validation, 256 interpolation and 256 extrapolation tasks in the second bank. The single-character task has a 25% best constant baseline. The 60 assessments used 15,360 additional logit calls. Zero qualified after correction.

| Method | Median interpolation exact | Best interpolation exact | Best extrapolation exact |
| --- | ---: | ---: | ---: |
| Random | 0.8% | 5.1% | 0.4% |
| Standard evolution | 10.2% | 12.9% | 0.4% |
| Adaptive hill | 0.0% | 0.4% | 10.5% |
| Adaptive evolution | 2.0% | 11.7% | 5.1% |

Standard evolution's median was 28.1% on discovery and 10.2% on interpolation. Its highest interpolation score was 33 of 256. The highest extrapolation score among all finalists was 27 of 256. Both ceilings are below the 25% constant baseline. Likelihood gain and individual correct replies are reported alongside the independent test verdict.

## Browser operation and reproducibility

Guided Search uses the existing evaluation and population loop. It can choose random, structured, standard evolution, adaptive hill and adaptive evolution on the same suite. Layer-guided search restricts adaptive proposals to a chosen tensor scope. Reference-guided search starts only from the explicitly declared trained root. Discovery fitness can use per-family exact match, byte match, class-balanced accuracy or target log probability, plus a constant-output penalty. The staged objective first rewards diverse first bytes and target probability, then emphasizes balanced greedy answers. Adaptive methods weight coordinate, configured scattered or scoped, and block proposals by past successes. Four consecutive improving or non-improving proposals adjust the rate and strength, bounded by the signed Q8 range and the mutation cap.

Each browser run uses one local Web Worker. Guided runs can pause, export a checkpoint, stop and resume from the checkpoint. Resume recomputes the saved proposal prefix, verifies its sequence fingerprint and winner, then restores the active time and remaining budget. Replay calls are reported separately from discovery. Experiment Lab compares the four study methods on the same selected families and budgets across seeds. Download or reopen archives through the existing IndexedDB storage.

### Browser profiling

Chromium 159.0.8154.6 ran two independent 4,096-call trials per measurement on the Apple M4. Across three repeats, median wall time including startup was 2,184 ms with one worker and 1,078 ms with two workers. Compiling with WASM SIMD gave 2,167 ms with one worker and 1,084 ms with two workers. Both builds returned identical winners, discovery likelihoods and greedy bytes on this workload. The static release uses the standard build. A single worker per interactive run keeps pause, stop and memory accounting within that run. Two-worker trials demonstrate throughput for independent searches.

Build the standard WASM and site, then run `npx playwright test benchmarks/guided-profile.spec.ts --project=chromium --workers=1` from `web/`. For the SIMD comparison, set `RUSTFLAGS="-C target-feature=+simd128"` for the WASM build and `MIND_PROFILE_VARIANT=simd` for the benchmark. The raw browser timings are in the study ZIP.

These commands reproduce the native studies in fresh directories. The hardware string is recorded in the archive. Replaying a published independent set reproduces the reported result.

```sh
python3 scripts/fetch-archives.py 5-6
cargo build --locked --release --manifest-path crates/mind-engine/Cargo.toml --example guided_study
crates/mind-engine/target/release/examples/guided_study pilot /tmp/minds6-pilot "hardware and runtime" 100,1000
crates/mind-engine/target/release/examples/guided_study search /tmp/minds6-FG "hardware and runtime" 100,1000,10000,100000
crates/mind-engine/target/release/examples/guided_study sensitivity /tmp/minds6-reference /tmp/minds6-FG /tmp/minds6-E
crates/mind-engine/target/release/examples/guided_study generalization /tmp/minds6-FG /tmp/minds6-H
python3 tests/check_guided_study.py
cargo test --locked --release --manifest-path crates/mind-engine/Cargo.toml
npm --prefix web run build
npm --prefix web run test:browser
```

[Phase 5 methodology and archives](research-methodology.md) · [Follow-up experiments](guided-discovery-follow-ups.md)
