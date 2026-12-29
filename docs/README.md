# Library of Minds documentation

Start with the [project README](../README.md) to try a model or run the browser app locally.

## Engine and model formats

- [Browser engine](browser-engine.md) covers Rust and WebAssembly, local tests, browser performance and deployment.
- [Model and export reference](reference.md) explains seed-based weights, Safetensors checkpoints and how to regenerate the test fixtures.
- [Complete Babel](complete-babel.md) specifies full Q8 addresses, tensor order, quantization and interchange.
- [Search engine](search-engine.md) describes exact and probability search, candidate order, saved runs and performance measurements.

## Research Lab

- [Byte capability benchmark](intelligence-benchmark.md) defines task families, scoring, controls and evidence requirements.
- [Weight research](weight-research.md) describes structured sampling, signed mutations and how to verify the results.
- [Evolution and experiment archives](evolution-engine.md) covers search methods, budgets, lineage and archive reconstruction.
- [Character repetition study](research-methodology.md) presents the experiments, downloadable results and reproduction commands.

- [Guided intelligence discovery](guided-discovery.md) presents the Phase 6 methods, experimental results and reproduction commands.
- [Reference models](reference-models.md) covers training, FP32/Q8 conversion and independent benchmarks.
- [Frozen-core reproduction](frozen-core-reproduction.md) compares FP32 and Q8 on retrieval and character selection across six seeds.
- [Frozen-core search](frozen-core-search.md) compares three Q8 mutation scopes and tests the winners on fresh prompts.
- [Behavioral Atlas](behavioral-atlas.md) explains the model profiles, interactive map and controls.
- [Quality-diversity search](quality-diversity.md) defines MAP-Elites, checkpoints and the paired Phase 7.3 experiments.
- [Phase 7.4 closing report](phase-7.4-report.md) answers the ten research questions and links each acceptance criterion to evidence. [Verify the release and replay Experiment Y](phase-7.4-reproduction.md)
- [Phase 7.4 methodology](phase-7.4-methodology.md) pins the Phase 7.3 baseline, reproduces an archived trial and documents which methods Phase 7.4 draws from the literature.
- [Phase 7.4 technical handoff](phase-7.4-handoff.md) records the research scope and acceptance criteria.
- [Phase 7.4 benchmark and preflight](phase-7.4-benchmark.md) defines the order-balanced tasks, control results, statistical decisions and held-out commitments.
- [Phase 7.4 trained retrieval references](phase-7.4-references.md) compares FP32 and canonical Q8 controls trained on both record orders.
- [Phase 7.4 fitness analysis](phase-7.4-fitness.md) compares eight objective functions and records the Character Selection search objective.
- [Phase 7.4 fitness landscape](phase-7.4-landscape.md) measures local Q8 neighborhoods, tensor interventions and mutation scales.
- [Phase 7.4 reverse search and recovery](phase-7.4-recovery.md) records loss curves, matched search results and the frozen damaged addresses for later controls.
- [Phase 7.4 FP32 evolution strategies](phase-7.4-es.md) records the versioned optimizer, simple controls and independent NumPy verification.
- [Phase 7.4 transformer ES](phase-7.4-es-transformer.md) compares FP32 and Q8 modes, quantization effects and recovery at matched costs.
- [Phase 7.4 representations and subspace search](phase-7.4-subspace.md) measures hidden-state readouts and interventions and compares affine Q8 search with full-space search.
- [Phase 7.4 MAP-Elites comparison](phase-7.4-atlas.md) tests mutation scale, newcomers and atlas definitions against matched search baselines.
- [Phase 7.4 final comparison](phase-7.4-final.md) compares pilot-supported methods from untrained starts and records the frozen held-out assessment.
- [Phase 7.5 supervised reference](phase-7.5-reference.md) pairs selection-first and direct retrieval training, with frozen FP32 and Q8 checkpoints and a replay of both tasks.
- [Phase 7.5 curriculum search draft](phase-7.5-curriculum-plan.md) proposes a paired comparison at equal cost. The pilot is on hold because none of the six Q8 references passed both criteria.
