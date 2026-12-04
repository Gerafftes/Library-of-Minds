# Evolution and experiment archives

The Research Lab evaluates the same 108,288-parameter byte transformer as Complete Babel. All inference, selection, mutation and weight statistics run in Rust. The browser loads the WebAssembly build in a worker. The native API exposes the same search session and archive types.

## Searches

Random search draws full Q8 addresses with the versioned uniform-byte sampler. Structured search draws from the selected tensor distribution. Hill climbing retains the highest-ranked candidate and mutates it once per step. Population evolution ranks each generation, carries its elites forward, cycles through the best parents, mutates their weights and fills the last slots with random newcomers. A newcomer or surviving initial model can win an evolutionary search. The winning record identifies its actual origin.

Selection sorts by descending mean teacher-forced target log probability on the discovery suite, then by ascending canonical model ID. Greedy exactness and byte scores accompany that ranking. Each comparison uses a fixed task family, task seed and round count. Discovery, validation and held-out are separate generator domains. The engine consumes and freezes the search before allowing a final assessment.

The initial evolution configuration has 32 candidates, four parents, two elites, 50 generations and 10% newcomers. The newcomer count is rounded to the nearest integer. The default mutation selects 0.1% of eligible weights and changes them by up to eight signed Q8 units. Patience counts completed generations without a strict likelihood improvement. Zero disables it.

## Execution and budgets

One native step evaluates at most one new candidate. Reused elites share scores and address storage. Encountering a previously evaluated model skips it and draws a new proposal. A bounded retry count ends a search whose proposals repeatedly duplicate previous models. The decode workspace reuses its tensor allocations across candidates.

Inference budgets count complete next-byte logits for the fixed suite. A search ends before evaluating a candidate that would exceed the budget. Archives record the actual counts of unique evaluated models, calls, tasks and target bytes. History records the incumbent and mean over generation members, including reused elites. A final, partially filled generation includes its actual member count. For hill climbing each generation proposes one candidate.

The time limit counts active wall time and is checked between candidate evaluations. One evaluation can straddle the deadline. The worker yields between short batches, processes pause and stop messages, and excludes paused time. Active memory accounting reserves space for the decode workspace, candidates and supplied roots, then charges each retained record and signed change. It is an application estimate. Native peak resident memory for the published study is reported separately. Local archive storage has its own byte budget. A full store leaves the current result available to export.

## Reconstruction and exchange

Each versioned JSON archive contains the engine, task, sampler, mutation, selection and address versions, architecture dimensions, configuration, runtime description, work counters, candidate records, generation history and a full hexadecimal winner address. The architecture array lists parameters, context bytes, vocabulary size, blocks, heads, embedding width and feedforward width, in that order. Browser runtime metadata includes the user agent and logical processor count.

A record stores its canonical ID, generation, root record, discovery metrics and one of three origins. A generated root records its distribution and seed. A supplied root points to a full address in the archive. A child points to an earlier parent record and carries its seed and actual signed edits. The parent and root IDs are the model IDs of the referenced records. Reconstruction checks the ID of the root and every replayed mutation, including its exact edit list. The one full winner address gives a second end-to-end check.

Weight Lab also stores hand-directed mutation chains locally. Their JSON records the complete root, each seed and mutation configuration, parent and child IDs and every signed edit. Loading a lineage checks each edge. Starting a search from the selected child embeds that chain in the experiment archive. An exhausted sparsity mutation freezes the incumbent when no eligible parent or configured newcomer can advance the search.

The browser stores finished runs in IndexedDB and exports them as JSON. Import checks metadata, graph structure and the reconstructed winner. It displays imported score claims as unverified. **Replay discovery** reruns the recorded number of evaluations and compares all candidate IDs, greedy exact rates and likelihoods. A matched local replay can run a new assessment. IndexedDB records prior held-out exposure for each versioned task family across browser tabs. Subsequent local assessments of the same family carry an exploratory label. Researchers must also account for test sets they viewed on other devices or in published archives. Imported historic searches still open via the original **Search** archive importer.

## Native entry points

Use `Session::new(config, starting_addresses)`, then call `step(active_milliseconds)` until `stopped()`. Pass an empty starting population for seeded generation. Call `finish(runtime)` to obtain the archive. `Archive::assess(rounds, finalists)` evaluates the frozen winner once on both independent splits and records its results. Supply the number of submitted finalists for the multiple-comparison threshold. `Archive::from_json` checks the encoded archive and `restore(record_index)` reconstructs any recorded model. The study example runs all four methods end to end.

See the [benchmark protocol](intelligence-benchmark.md), [samplers and signed mutations](weight-research.md) and [measured trials](research-methodology.md).
