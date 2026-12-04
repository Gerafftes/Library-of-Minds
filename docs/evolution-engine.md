# Evolution and experiment archives

The Research Lab runs Complete Babel's 108,288-parameter byte transformer. Rust handles inference, selection, mutation and weight statistics. A browser worker runs the WebAssembly build. Native callers use the same search session and archive types.

## Searches

Random search draws full Q8 addresses with the versioned uniform-byte sampler. Structured search uses the selected tensor distribution. Hill climbing mutates the top candidate once per step. Population evolution ranks each generation and retains its elites. It cycles through the best parents, mutates them and fills the last slots with random newcomers. The winner's record shows its origin, including newcomers and surviving initial models.

Rank by descending mean teacher-forced target log probability on discovery. Break ties by ascending canonical model ID. Records also give greedy exactness and byte scores. Comparisons fix the family, task seed and round count. Discovery, validation and held-out use separate generator domains. The engine consumes and freezes the search before final assessment.

Evolution defaults to 32 candidates, four parents, two elites and 50 generations. The 10% newcomer count rounds to the nearest integer. Mutation changes 0.1% of eligible weights by up to eight signed Q8 units. Patience counts completed generations without a strict likelihood gain. Zero disables it.

## Execution and budgets

A native step evaluates at most one new candidate. Elites reuse scores and address storage. Duplicate proposals trigger a redraw. Repeated duplicates end the search at the retry limit. The decoder reuses tensor allocations across candidates.

The inference budget counts full next-byte logits evaluations for the fixed suite. Search stops before a candidate would exceed it. Archives count unique models evaluated, calls, tasks and target bytes. History records the incumbent and generation mean, including reused elites. A partial final generation records its actual size. Hill climbing proposes one candidate per generation.

The worker checks active wall time between evaluations, so one can run past the deadline. It yields between short batches to handle pause and stop messages. Paused time is excluded. The memory estimate reserves space for the decode workspace, candidates and supplied roots. It then charges each retained record and signed edit. The published study reports native peak resident memory separately. Local archives have a separate byte budget. A full store still allows export.

## Reconstruction and exchange

Versioned JSON archives record engine, task, sampler, mutation, selection and address versions. They include architecture dimensions, configuration, runtime, work counters, candidates, generation history and the full hexadecimal winner address. The architecture array lists parameter count, context bytes, vocabulary size, blocks, heads, embedding width and feedforward width in order. Browser metadata adds user agent and logical processor count.

Each record gives its canonical ID, generation, root record, discovery metrics and origin. Generated roots record a distribution and seed. Supplied roots reference a full archived address. Children reference an earlier parent and store a seed and actual signed edits. Parent and root IDs identify the referenced models. Reconstruction checks the root ID, then each mutation's edit list and model ID. The full winner address provides a second check.

Weight Lab stores manual mutation chains locally as JSON. Each chain includes the full root, every seed and mutation configuration, parent and child IDs and signed edits. Loading checks every link. A search starting from the selected child embeds the chain in its archive. Exhausted sparsity mutation freezes the incumbent if no eligible parent or configured newcomer can advance the search.

The browser saves finished runs in IndexedDB and exports JSON. Import checks metadata, graph structure and the reconstructed winner. Imported scores carry an unverified label. **Replay discovery** repeats the recorded evaluations and compares every candidate ID, greedy exact rate and likelihood. A matching local replay allows a new assessment. IndexedDB tracks held-out exposure by versioned family across tabs. Later local assessments of that family carry an exploratory label. Account for tests seen on other devices or in published archives. The original **Search** importer still opens historic searches.

## Native entry points

Start with `Session::new(config, starting_addresses)`. An empty population uses seeded generation. Call `step(active_milliseconds)` until `stopped()`, then `finish(runtime)` for the archive. `Archive::assess(rounds, finalists)` evaluates the frozen winner once on both independent splits and records results. Pass the submitted finalist count for the multiple-comparison threshold. `Archive::from_json` checks the encoded archive. `restore(record_index)` reconstructs any recorded model. The study example runs all four methods end to end.

See the [benchmark protocol](intelligence-benchmark.md), [samplers and signed mutations](weight-research.md) and [measured trials](research-methodology.md).
