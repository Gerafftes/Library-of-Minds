# Phase 7.3 quality-diversity search

The search uses MAP-Elites to maintain one model per behavioral cell. It compares with Random Search and Standard Evolution using the same Rust engine, byte tasks and evaluation budget. [Mouret and Clune](https://arxiv.org/abs/1504.04909) · [Study plan](results/phase7-3/plan.json) · [Study results](results/phase7-3/report.md)

## Comparable runs

Within each paired trial, all three arms begin with the same canonical Q8 root and the same projected random newcomers. The initialization seed determines the root. The search seed and proposal ordinal determine the newcomer or mutation seed. The sampler, absolute number of changed weights and mutation strength are fixed across the arms. Trained controls enter only mapping and independent assessment.

- **Random Search** continues using independent projected proposals from the declared sampler.
- **Standard Evolution** keeps the eight highest-ranked distinct models globally. It samples uniformly from this population for signed Q8 mutations.
- **MAP-Elites** samples uniformly from the occupied cells in canonical row-major order and mutates the selected elite.

Random Search and Standard Evolution maintain passive atlases from every evaluated candidate. Their proposal selection never reads the atlas. Ties in either archive or evolution population favor the lexicographically lowest canonical model ID. The three scopes use the Phase 7.2 parameter mask. Projecting each newcomer through the mask keeps the root's frozen codes intact. The absolute mutation count stays the same across Full Model (108,288 codes), Frozen Core (41,216) and Output-only (16,640). [Phase 7.2 masks and benchmarks](frozen-core-search.md)

## Quality, coverage and work

`actual-then-log-target-v1` ranks candidates by raw exact match for Character Selection or pair exact match for Retrieval, then by mean natural log target probability, then by model ID. The QD score sums the **primary** accuracy of each cell elite. Coverage is occupied cells divided by 100. The report also records mean and maximum elite quality, the elite score distribution, distinct addresses and the first logical call count at which each cell was observed. An improved cell has a strict accuracy or likelihood increase after its first occupant. Canonical tie replacements have a separate count.

Each candidate uses a complete profile. Repeats count against the same logical budget and cell census. Candidates already retained as elites or evolution parents reuse their profile. For Output-only, the readout input is computed once per discovery prompt and shared for the frozen trunk. The engine counts logical logits, executed Transformer calls, executed readouts, Transformer prompt bytes, active compute time and accounted working memory separately. Reported accounted bytes cover the engine's working-set estimate. JavaScript and serialization buffers have independent archive limits. Restoring an Output-only checkpoint lazily rebuilds the readout cache when it next needs inference.

## Checkpoints

The `behavioral-atlas-v1` JSON checkpoint records format versions, all bin edges, benchmark condition and seed, search parameters, the versioned root recipe and canonical root ID, mask and frozen tensor hashes, work counters, the identity census, and any independent assessments. The archive stores one full hex address per retained model, referenced by cell and, for Standard Evolution, by the parent population. It also stores the model's proposal ordinal, origin and mutation seed with its parent ID. The bounded event history omits older individual proposals. The root, config and proposal stream allow full lineage replay. Discarded weights are absent. An import checks canonical identities, masks, cells and budgets before allowing continuation.

Use **Start search**, **Pause**, **Resume** or **Stop** in the lab. **Compare all three** runs a paired comparison with the current settings. The lab saves completed searches, paused and stopped checkpoints, and imported maps to the Research Lab IndexedDB. Storage settings cap the engine working set estimate, JSON size, retained lineage events and local archive storage. An exported checkpoint can be restored in another browser. The continuation reproduces the proposal order, cell state and rankings. Runtime and physical Transformer calls can differ after cache rebuilds.

## Reproduce the native study

From the repository root, extract the `finalists/` directory from the checksummed Phase 7.2 independent assessment archive. This directory already contains the frozen Phase 7.2 finalists and the trained Phase 7.1 controls. The native runner reads the study plan compiled into the example. [Phase 7.2 release assets](https://github.com/Gerafftes/Library-of-Minds/releases/tag/phase-7.2)

```sh
cargo build --locked --release --manifest-path crates/mind-engine/Cargo.toml --example behavioral_atlas_study
study=crates/mind-engine/target/release/examples/behavioral_atlas_study
results=/tmp/library-of-minds-phase73
references=/tmp/phase72-assessment/finalists
"$study" pilot "$results" "$references" 4
"$study" search "$results" 6
"$study" mapping "$results" "$references" 3
"$study" freeze "$results" "$references"
"$study" assess "$results" 4
python3 tests/check_behavioral_atlas.py "$results" --out docs/results/phase7-3
```

Install Matplotlib before regenerating the figures. The Python verifier can also run without an output directory or plotting dependencies. The `freeze` command writes the full addresses and comparisons before the `assess` command evaluates independent banks. Discovery, validation and held-out tags start with `8`, `9` and `a` respectively. The held-out variants cover fresh base prompts, braces as delimiters, changed value positions or swapped record order, new input symbols, new target codes and joint recoding. The new alphabet is `EFGH`.

```sh
cargo test --locked --release --manifest-path crates/mind-engine/Cargo.toml --test behavioral_atlas
sh scripts/build-wasm.sh
cargo run --locked --quiet --release --manifest-path crates/mind-engine/Cargo.toml --example behavioral_atlas_study -- parity | node tests/wasm-behavioral-atlas-parity.mjs
python3 scripts/fetch-archives.py 5-6
cd web && npm run build && npm run test:browser
```
