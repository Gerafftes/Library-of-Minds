# Phase 7.4 methodology and Phase 7.3 baseline

Baseline recorded on 11 December 2026. Scope follows [the technical handoff, §§1–5](phase-7.4-handoff.md).

## Source and release provenance

The original workspace was a source snapshot without Git metadata. All 195 tracked paths matched the GitHub checkout byte for byte. The release tag `phase-7.3` points to `59f961d67628c6a5b8851b467e8469a0ad822337`, an ancestor of GitHub `main` at merge commit `7fc94a06f8ccc86eeb9f6b0e05221272d703240d`. Both commits have tree `27daaebc68d94f233219a29fa8cf51fe73dc286f`. The documentation branch starts from the release commit.

| Release | Tag commit | Experiment archives |
| --- | --- | --- |
| [7.1](https://github.com/Gerafftes/Library-of-Minds/releases/tag/phase-7.1) | `6e4c49b1bdda96c28ba3f8a44944d86f4fafe555` | Character Selection and retrieval. Datasets, FP32 checkpoints, canonical Q8 addresses where applicable, predictions, logits and parity reports. |
| [7.2](https://github.com/Gerafftes/Library-of-Minds/releases/tag/phase-7.2) | `5ce941bd9d84df91a4644a19b6a0c7addc3dadac` | Character and retrieval search plus independent assessment. Trial configs, milestones, lineage, frozen finalist addresses, controls and runtime verification. |
| [7.3](https://github.com/Gerafftes/Library-of-Minds/releases/tag/phase-7.3) | `59f961d67628c6a5b8851b467e8469a0ad822337` | Character and retrieval search, population mapping, and independent assessment. Includes the study plan, milestones, atlas checkpoints, frozen selection and per-model assessment. |

All three GitHub releases are published prereleases. GitHub's asset digests match the manifests committed for [7.1](results/phase7-1/SHA256SUMS), [7.2](results/phase7-2/SHA256SUMS) and [7.3](results/phase7-3/SHA256SUMS). All nine local release ZIPs match those hashes and pass ZIP integrity checks. Local WASM reproduced 215,040 archived Phase 7.1 Q8 logit rows bit for bit and matched all 720 FP32 probes. The Phase 7.2 verifier checked 132 main search archives, 436 milestones and 392 assessment banks. The Phase 7.3 verifier checked 378 milestones, 440 mapping cells and 378 independent banks across 54 frozen addresses.

## Implementation and data inventory

The baseline is a two-block causal byte transformer with four attention heads, width 64, feed-forward width 128, learned absolute positions and 128-byte context. The 30 tensors contain 108,288 parameters. Complete Babel stores one signed code per parameter at fixed tensor scales in `babel-q8-v1` and uses FP32 kernels after decoding. Keep the architecture and codec as the common reference. [Architecture and codec](complete-babel.md)

| Area | Phase 7.3 baseline |
| --- | --- |
| Mutation and sampling | [`research_weights/`](../crates/mind-engine/src/research_weights) implements six seeded priors and `signed-q8-mutation-v1`. Operators cover single or multiple indices, one layer, biases, LayerNorm and zeroing small nonzero codes. Edits use distinct coordinates, a seeded signed step and clipping, with realized deltas recorded. Phase 6 adds [adaptive mutation](../crates/mind-engine/src/guided/adaptive_mutation.rs) and [controlled interventions](../crates/mind-engine/src/guided/sensitivity.rs). Phase 7.2 compared 17 edits with 0.1% of the mutable scope. Phase 7.3 fixed 17 edits with maximum strength 8 Q8 units. |
| Evolution | [`evolution/`](../crates/mind-engine/src/evolution) supports random search, hill climbing, generational evolution and masked search. Phase 7.2 used eight slots, two parents, one elite and one immigrant per generation. Phase 7.3 uses a separate steady-state loop. Standard Evolution retains the eight best distinct candidates and samples a parent uniformly. Random Search continues with projected architecture-aware draws. [Evolution engine](evolution-engine.md) · [Phase 7.2 protocol](frozen-core-search.md) · [Phase 7.3 protocol](quality-diversity.md) |
| Fitness | [`guided/fitness.rs`](../crates/mind-engine/src/guided/fitness.rs) holds the Phase 6 objectives and the six Phase 7.2 objectives, including likelihood and the fixed combined score. [`answer_metrics.rs`](../crates/mind-engine/src/guided/answer_metrics.rs) reports raw exact, answer mass, conditional target probability, restricted argmax accuracy and paired reactions. Phase 7.3's `actual-then-log-target-v1` ranks by raw exact for selection or pair exact for retrieval, then by mean target log probability, then ascending model ID. |
| Frozen Core | [`guided/parameter_mask.rs`](../crates/mind-engine/src/guided/parameter_mask.rs) derives masks from canonical tensors and checks frozen hashes against the root. Full Model exposes 108,288 codes. Frozen Core exposes 41,216 codes in the token and position embeddings and byte head. Output-only exposes 16,640 byte-head codes and caches the frozen trunk's prompt representations. |
| MAP-Elites | [`behavior/`](../crates/mind-engine/src/behavior) implements `behavioral-search-v1`, `behavior-profile-v1` and `behavioral-atlas-v1`. The fixed 10 × 10 grid uses normalized greedy-byte entropy and mean correct-reaction rate. MAP-Elites draws uniformly from occupied cells after the shared eight-candidate initialization. Random and Standard Evolution build passive atlases with identical bins and quality. QD score sums cell elites' primary accuracies. Candidate, logical logit, Transformer, readout and cache counts have separate fields. [Atlas definitions](behavioral-atlas.md) |
| Reference models | Phase 6 D supplies FP32 and Q8 controls for character selection, copy, pattern, ones-digit arithmetic and logic, including arithmetic QAT. Phase 7.1 has 60 training or control runs across two tasks, five arms and six seeds. The bypass arm uses a special execution path. The other four arms have 48 canonical Q8 files. Phases 7.2–7.3 reuse 36 trained Output-only, Frozen Core and Full Training models as assessment controls. Phase 7.3 mapping also includes 14 gradient-free Phase 7.2 finalists. [Phase 6 models](reference-models.md) · [Phase 7.1 reproduction](frozen-core-reproduction.md) |
| Datasets | Phase 6 [Benchmark V2](intelligence-benchmark.md) defines balanced discovery, validation and held-out banks. Phase 7.1 enumerates training tags `1000`–`10ff` with `ABCD` targets and evaluates separate tag ranges and perturbations. The [Phase 7.2 and 7.3 generator](../crates/mind-engine/src/guided/frozen_core.rs) versions the byte tasks as `frozen-core-byte-tasks-v1` and `behavioral-atlas-byte-tasks-v1`. Their discovery seeds are 7211 and 7311. Each discovery bank costs 48 logical logits. Retrieval covers both queries across distinct value assignments with the records always in key order `a,b`. Assessment uses 64 tags per bank, a validation bank and six held-out conditions. Phase 7.2 uses `WXYZ` and Phase 7.3 `EFGH` for recoding. [Phase 7.3 study plan](results/phase7-3/plan.json) |

Phase 7.2 reports 391,636 candidates and 18,798,528 logical logits. Phase 7.3 reports 329,976 candidates and 15,838,848 logical logits in the main search. Both match the handoff. At 99,984 logits, Random Search occupied more cells than MAP-Elites in all 36 paired runs. The pooled character atlas has 12 MAP-Elites cells and 11 Random Search cells. MAP-Elites and Standard Evolution shared the same median coverage per task. The shared search seed repeats the Full Model random newcomer stream across roots. These comparisons describe the measured configuration. [Phase 7.2 findings](frozen-core-search.md) · [Phase 7.3 findings](results/phase7-3/report.md)

Trained Q8 controls establish that the architecture represents the familiar task mappings. Frozen Core and Full Training each had median 100% fresh retrieval pair exact, and every model in both groups had 0% after swapping records. A fixed-position query control also drops from 100% to 0%. Phase 7.2 found no Frozen Core search advantage at its tested budgets. In Phase 7.3, none of 18 selected search elites cleared the chance controls on any independent bank. Its simultaneous intervals have a half-width of 27.42 percentage points and resolve large effects. Order-independent retrieval and the causes of low search coverage remain open. Previously published banks now serve as regression and diagnostic data. [Phase 7.3 independent assessment](results/phase7-3/report.md#p-independent-generalization)

## Literature and transfer

### Qiu et al. · Evolution Strategies, arXiv v3

**Direct transfer.** Algorithm 1 samples independent standard Gaussian vectors, evaluates each perturbed parameter vector and updates the common center using normalized rewards. Algorithm 2 specifies reward z-scores and replays noise from candidate seeds during ordered accumulation. For the FP32 reference, use `θᵢ = θ + σ εᵢ`, `Zᵢ = (Rᵢ − mean(R)) / std(R)` and `θ_next = θ + (α/N) Σᵢ Zᵢ εᵢ`. The reference update has no `1/σ` factor. Within an iteration, compare candidates on identical discovery prompts. Record candidate seeds so the evaluator and reducer reconstruct the same vectors. [Qiu et al. v3, §3 and Algorithms 1–2](https://arxiv.org/html/2509.24372v3#S3)

**Project adaptations.** Algorithm 2 perturbs and restores parameters in place and broadcasts the new center to worker processes. Use reusable Rust buffers populated from a fixed center to avoid accumulation drift. Use independent noise across coordinates as in Algorithm 1. The appendix reports a partially correlated implementation that reseeds each layer. Define and record the standard-deviation convention, and log skipped updates when rewards have zero spread. The untrained initializer, byte-task fitness, masks, canonical Q8 projection, latent FP32/Q8 evaluation, projected Q8, antithetic, rank-based and layer-scaled arms are project choices. Validate the update against an independent numerical reference and simple controls before interpreting transformer results. [Qiu et al. v3, §3 and Appendix A.1](https://arxiv.org/html/2509.24372v3)

The paper studies post-training on pretrained LLMs, including Countdown, conciseness, math and puzzle tasks. Its comparisons concern models with acquired capabilities and a different scale, reward structure and distribution of starting weights. Whether the ES update can find useful behavior starting from this project's untrained transformer remains an empirical question. [Qiu et al. v3, §§4–6](https://arxiv.org/html/2509.24372v3#S4)

### Mouret & Clune · MAP-Elites

**Direct transfer.** Choose behavior descriptors and discretize them. Start from random candidates, sample parents uniformly from occupied cells and apply variation. Compare a child to the incumbent of its own cell, inserting it when the cell is empty or quality improves. Keep cell occupancy and elite quality visible. The paper illustrates this recipe with neural-network and robot domains. [Mouret & Clune, Fig. 2 and §3](https://arxiv.org/html/1504.04909v1#S3)

**Project adaptations.** The current binary-address search defines its own bins, behavior descriptors, deterministic tie break, mask projection, local Q8 variation and matched passive atlases. Continued global draws give Random Search a different proposal distribution after initialization. The 7.3 data establish the coverage gap, while mutation scales, immigrant rates and descriptor compression remain candidate explanations. Compare search methods on the fixed 10 × 10 map and equal logical budgets. Report alternative maps with their own definitions and distinguish per-run occupancy from the union. Unselected sampler counts estimate frequency for their declared prior and prompts. Selected elites describe the search. [Phase 7.3 study](results/phase7-3/report.md) · [John's atlas proposal](https://discuss.huggingface.co/t/library-of-minds-a-library-of-babel-for-untrained-transformers/193117/3)

### Zhong & Andreas · Random transformers

**Direct transfer.** Freeze randomly initialized transformer blocks while learning the input and output interface, with full training and restricted-interface controls. The paper reports strong performance on synthetic algorithmic tasks at width 1024, with weaker outcomes for head-only training and important limitations on memorization and language modeling. In §6.1, compare captured hidden-state variance explained by top principal components with the same number of highest-variance neuron coordinates. Appendix F measures task performance after subspace interventions, which adds evidence beyond explained variance. Their “random transformer” has a learned interface. [Zhong & Andreas, §§4–6 and Appendix F](https://arxiv.org/html/2410.04368v1)

**Project adaptations.** Apply those analyses to the existing width-64 byte model and to matched random, trained and search-selected cohorts. Add orthogonal random projections, component removal and diagnostic readouts. Keep fitted bases and readouts confined to development data when assessing transfer. A fixed parameter update basis `θ = θ₀ + Bz` constrains the search itself. Its performance is a separate hypothesis from low-dimensional hidden activations. Q8 export and re-evaluation use the canonical codec. [Technical handoff, §§25–28](phase-7.4-handoff.md#25-hidden-state-explorer)

### John's FP32 experiments and diagnostics

**Direct transfer already tested in Phase 7.1.** John's five arms shared initializations and minibatches for six seeds, using 600 AdamW updates, batch size 64 and learning rate 0.003. Training embeddings plus byte head reached 100% raw exact on both base tasks at every seed, with the random core and final normalization frozen. Head-only retrieval reached 49.22% median raw exact, 4.43% median pair exact, and repeated the same answer across most query pairs. The bypass arm stayed at 25% raw. The base tests use new tags and familiar layouts and values. The reported outcomes are counts from a Colab experiment. John retained no checkpoints for an independent weight audit. Phase 7.1 reproduced the published base counts at the reported precision and added CPU, canonical Q8 and independently perturbed format checks. [John's experiments](https://discuss.huggingface.co/t/library-of-minds-a-library-of-babel-for-untrained-transformers/193117/3) · [Phase 7.1 reproduction](frozen-core-reproduction.md)

**Direct diagnostics.** For one-byte targets, `log p(target) = log answer mass + log conditional target probability`. Keep raw 256-byte exact match as the output measure, restricted argmax as a readout diagnostic, and track query flips, relevant-value changes and irrelevant changes on matched prompts. John's retrospective count of five Phase 6 evolution finalists yielded 127/1,280 raw hits and 317/1,280 valid bytes. The two counts distinguish answer-alphabet preference from choosing the correct byte. Fixed-model delimiter and symbol probes also motivate independent input and output recoding. [John's diagnostics, §§4–6](https://discuss.huggingface.co/t/library-of-minds-a-library-of-babel-for-untrained-transformers/193117/3)

**Project adaptations.** Put both record orders inside a new versioned discovery bank and group the four outcomes for each record pair across both orders. This directly tests the shortcut exposed by the historical held-out swap. Compare the existing score terms with paired and order-invariant metrics before selecting an objective. Use matched oracle, fixed-position, first-value, constant and chance controls. Freeze selection and reserve fresh confirmation banks. Trained controls and recovery roots have separate provenance from primary search starting at untrained models. [Technical handoff, §§7–10](phase-7.4-handoff.md#7-benchmark-engine-überprüfen)

## Reproduced Phase 7.3 trial

Replayed Two-Key Associative Retrieval, MAP-Elites, Full Model, root seed `73`, search seed `73001`, discovery seed `7311`, using Rust 1.96.0 on macOS ARM64. The sample was chosen from the ordinary middle tier and needs no trained reference inputs. All three archived milestones (960, 9,984 and 99,984 logical logits) and the final checkpoint match as parsed JSON after removing only `duration_micros` from their work records. The match includes the root ID, proposal ID census, retained addresses, stored lineage, metrics, work counts and cell elites. The final state has 2,083 unique models, six occupied cells, zero pair exact for every elite, and a QD score of zero. Normalized checkpoint SHA-256 is `d39b6533b8df48393bab971b73ece1f4a3ee58890ffbfbc6f5ac64cfa1b987ae`. [Phase 7.3 release](https://github.com/Gerafftes/Library-of-Minds/releases/tag/phase-7.3)

From a repository with the `phase-7.3` tag, use its unmodified runner. Narrow the job list in a temporary source copy to MAP-Elites, Full Model and seed 73. The runner evaluates both benchmarks. Compare the retrieval entry.

```sh
sample=$(mktemp -d)
mkdir "$sample/source"
git archive phase-7.3 | tar -xf - -C "$sample/source"
plan="$sample/source/docs/results/phase7-3/plan.json"
jq '.search.methods=["map_elites"] | .search.scopes=["full_model"] | .search.initialization_seeds=["73"]' \
  "$plan" > "$sample/plan.json"
mv "$sample/plan.json" "$plan"
gh release download phase-7.3 -R Gerafftes/Library-of-Minds \
  -p phase7-3-retrieval-search.zip -D "$sample"
awk '$2 == "phase7-3-retrieval-search.zip"' docs/results/phase7-3/SHA256SUMS > "$sample/retrieval.sha256"
(cd "$sample" && shasum -a 256 -c retrieval.sha256)
cd "$sample/source"
cargo build --locked --release --manifest-path crates/mind-engine/Cargo.toml --example behavioral_atlas_study
crates/mind-engine/target/release/examples/behavioral_atlas_study search "$sample/replay" 1
python3 - "$sample" <<'PY'
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

sample = Path(sys.argv[1])
name = "retrieval-full_model-map_elites-73.json"

with ZipFile(sample / "phase7-3-retrieval-search.zip") as release:
    for folder in ("middle", "milestones"):
        member = f"search/{folder}/{name}"
        archived = json.loads(release.read(member))
        replayed = json.loads((sample / "replay" / member).read_bytes())
        for data in (archived, replayed):
            if folder == "middle":
                del data["atlas"]["work"]["duration_micros"]
            else:
                for milestone in data:
                    del milestone["view"]["work"]["duration_micros"]
        assert replayed == archived, member
        if folder == "middle":
            normalized = json.dumps(replayed, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            print(hashlib.sha256(normalized.encode()).hexdigest())
        print(f"Matched {member}")
PY
```

For all historical experiments, use the [full study reproduction commands](quality-diversity.md#reproduce-the-native-study). The exact tag passed GitHub's Rust and WebAssembly checks and all 124 browser tests across four projects. Local verification also passed the Python fixtures and evidence checks, Rust formatting, Clippy, release tests, all eight workflow parity commands and the production web build. The local browser suite passed 93 tests across Chromium, WebKit and mobile. Its Firefox cases stopped at browser launch on macOS, and a short-link test route reported a callback error during local teardown. [GitHub Actions for the release commit](https://github.com/Gerafftes/Library-of-Minds/actions/runs/48654925601)
