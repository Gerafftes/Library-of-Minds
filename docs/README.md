# Library of Minds documentation

Start with [model 226](../README.md#try-model-226), [run the app locally](../README.md#run-the-browser-app-locally) or browse the [papers and discussion](references.md).

See [Reusing Library of Minds research](LICENSE.md) for licenses and attribution.

## Phase 7.5 · Does copying help retrieval?

- [Supervised reference](phase-7.5-reference.md) compares two training paths on six paired seeds. [Protocol](phase-7.5-reference-plan.md) · [Results by seed](results/phase7-5/reference/by-seed.csv) · [Replay](phase-7.5-reference.md#verify-and-replay-the-recorded-predictions)
- [Curriculum search draft](phase-7.5-curriculum-plan.md) proposes a comparison at equal cost. The pilot is on hold because none of the six Q8 references passed both the retrieval and retention criteria.

## Engine and model formats

- [Browser engine](browser-engine.md) covers Rust and WebAssembly, local tests, browser performance and deployment.
- [Model and export reference](reference.md) explains seed-based weights, Safetensors checkpoints and how to regenerate the test fixtures.
- [Complete Babel](complete-babel.md) specifies full Q8 addresses, tensor order, quantization and interchange.
- [Search engine](search-engine.md) describes exact and probability search, candidate order, saved runs and performance measurements.

## Research Lab

- [Byte capability benchmark](intelligence-benchmark.md) defines task families, scoring, controls and evidence requirements.
- [Weight research](weight-research.md) describes structured sampling, signed mutations and how to verify the results.
- [Evolution and experiment archives](evolution-engine.md) covers search methods, budgets, lineage and archive reconstruction.
- [Behavioral Atlas](behavioral-atlas.md) explains the model profiles, interactive map and controls.

## Phases 5 and 6 · Search and trained references

- [Character repetition study](research-methodology.md) presents the experiments, downloadable results and reproduction commands.
- [Guided intelligence discovery](guided-discovery.md) presents the Phase 6 methods, experimental results and reproduction commands.
- [Reference models](reference-models.md) covers training, FP32/Q8 conversion and independent benchmarks.

## Phases 7.1–7.3 · Frozen cores and behavior

- [7.1 · Frozen-core reproduction](frozen-core-reproduction.md) compares FP32 and Q8 on retrieval and character selection across six seeds.
- [7.2 · Frozen-core search](frozen-core-search.md) compares three Q8 mutation scopes and tests the winners on fresh prompts.
- [7.3 · Quality-diversity search](quality-diversity.md) defines MAP-Elites, checkpoints and the paired experiments. [Atlas results](results/phase7-3/report.md)

## Phase 7.4 · Why the searches stalled

The [closing report](https://github.com/Gerafftes/Library-of-Minds/blob/phase-7.4/docs/phase-7.4-report.md) answers ten research questions and links each acceptance criterion to evidence. [Verify the release and replay Experiment Y from the release tag](https://github.com/Gerafftes/Library-of-Minds/blob/phase-7.4/docs/phase-7.4-reproduction.md).

| Topic | Methods and results |
| --- | --- |
| Study design | [Scope and acceptance criteria](phase-7.4-handoff.md) · [Baseline and methodology](phase-7.4-methodology.md) |
| Measuring retrieval | [Benchmarks and controls](https://github.com/Gerafftes/Library-of-Minds/blob/phase-7.4/docs/phase-7.4-benchmark.md) · [Trained references](phase-7.4-references.md) · [Fitness functions](phase-7.4-fitness.md) |
| Changing weights | [Fitness landscape and mutation scales](phase-7.4-landscape.md) · [Reverse search and recovery](phase-7.4-recovery.md) |
| Evolution strategies | [FP32 optimizer and NumPy verification](phase-7.4-es.md) · [Transformer experiments in FP32 and Q8](phase-7.4-es-transformer.md) |
| Exploring the model space | [Representations and subspace search](phase-7.4-subspace.md) · [MAP-Elites and atlas coverage](phase-7.4-atlas.md) |
| Independent evaluation | [Final comparison and held-out assessment](phase-7.4-final.md) |
