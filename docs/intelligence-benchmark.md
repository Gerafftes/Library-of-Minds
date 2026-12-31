# Byte capability benchmark

The Rust benchmark tests frozen Q8 Babel addresses on short synthetic tasks with known answers. Results include model ID, benchmark version `byte-capability-profile-v1`, generator version `balanced-byte-tasks-v1`, exact rates by family and raw answers. Each capability claim covers one named family.

## Tasks and splits

`tasks(family, split, seed, rounds)` accepts 1 to 64 rounds. Each round covers every answer class once. SplitMix64 samples 64 variants without replacement and shuffles item order separately. More rounds extend the dataset. Different seeds can select the same items within a split. Check confirmatory items against previous exposures. ASCII prompts and answers fit the 128-byte window together.

| Family | What must be generated | Tasks per round | Output bytes per task |
|---|---|---:|---:|
| Character | Echo the requested symbol after a worked example | 2 | 1 |
| Pattern | Continue a repeating three-symbol cycle | 4 | 2 |
| Sequence | Supply the next term of an arithmetic progression | 10 | 1 |
| Arithmetic | Evaluate integer addition or subtraction | 10 | 1 |
| Logic | Evaluate a parenthesized Boolean expression in T/F notation | 2 | 1 |
| Copy | Copy the designated three-letter string from two strings | 4 | 3 |
| Language | Complete a present-tense English clause with *am* or *is* | 2 | 2 |
| Instruction | Select a one-indexed letter from a four-letter word | 4 | 1 |

Discovery guides selection and mutation. Validation checks candidates during development. Held-out tests the frozen candidate. Each split has its own seed domain, wording and inputs. Base seed, family, split and generator version recover the split seed, prompts, labels and pairings. Character-based tasks use disjoint answer alphabets. Sequence steps, arithmetic operands and Boolean expression instances occupy disjoint integer classes. Grammar splits use separate location words and third-person subjects. Every arithmetic round covers each digit once, including 4.

## Scores and cost

Greedy decoding considers all 256 bytes with the engine's tie rule. Each byte feeds the next step, including invalid UTF-8. Target length sets the budget because Babel lacks an EOS token. Examples retain raw bytes.

* Exact rate counts whole-answer matches. Each family and split reports the count and fraction.
* Byte match rate divides matching positions by target bytes. ASCII bytes correspond to characters.
* Repetition rate measures equal adjacent bytes within answers. Divide by adjacent positions, or report zero for one-byte-only suites. Dominant output rate gives the most frequent whole answer's share, even for one-byte tasks.
* Mean log probability averages target-byte log-softmax scores in natural log units. Teacher forcing feeds back each correct byte and uses the Phase 3 probability calculation.
* Mean output entropy averages Shannon entropy in nats across greedy contexts. A uniform 256-way distribution has entropy ln(256).

The engine counts next-byte logits evaluations. For one-byte answers, both streams share the prompt and one call. Longer answers of length *L* cost *2L* calls, half per stream. Shuffling reuses greedy bytes. `inference_budget(&tasks)` gives the exact count in advance. One Character discovery round costs two calls and scores two target bytes per model. Runtime also depends on prompt token count.

## Controls and independent evidence

The constant control returns the most frequent full target per family and split. Random-answer control guesses uniformly among distinct valid suite answers. Its expected rate is one divided by the class count. Uniform-byte guessing gives a length-*L* target probability 256 raised to −*L*. Mixed suites weight family and split controls by task count.

The shuffled control pairs actual responses with other targets in the same family, split and round. A fixed, model-independent seed orders the classes. Swapping across the midpoint gives each target a different class. Vocabulary, target length and output distribution stay fixed. All generated tasks qualify. Custom profiles record how many qualify.

A one-sided exact sign test counts rounds where actual hits beat or trail shuffled hits. It skips ties. Against the stronger constant or random-answer control, use the conservative one-sided Hoeffding bound `exp(-2 × rounds × positive_exact_advantage²)`. Each counterbalanced round counts once, regardless of repeated answers. Both checks assume exchangeable control assignments and rounds sampled from the specified generator.

Validation or held-out evidence requires at least 16 complete, distinct generator rounds, positive shuffled advantage and both bounds at or below 0.01 / 8. The engine regenerates qualifying suites to reject duplicates, partial rounds, relabelled items and mixed inputs. Discovery cannot qualify. Always answering four scores exactly 10% on arithmetic and ties both shuffled and constant controls.

`confirmed(validation, held_out, finalists)` labels a capability only if both independent splits qualify for the same model ID, family and scoring versions. Divide 0.01 by eight families and by the number of submitted finalists. Freeze families, finalists and seeds before viewing held-out results. Further selection needs a fresh independent final test with enough unused tasks. Paired diagnostics, absolute improvement and sample sizes remain available at any score.

## Reproduce the checks

To regenerate the fixture, activate the reference environment. [Python setup](reference.md#regenerate-test-fixtures)

```sh
python tests/reference/generate_benchmark_reference.py
cargo test --locked --release --manifest-path crates/mind-engine/Cargo.toml --lib benchmark::
cargo test --locked --release --manifest-path crates/mind-engine/Cargo.toml --test benchmark_reference
```

Unit tests solve each visible prompt across families, splits and variants. They check class balance, budgets and disjointness, and exercise constant, meaningless and oracle answers. The independent Python fixture uses the existing PyTorch transformer, Q8 decoder, double-precision log-softmax and categorical entropy. A bias-only address and a seeded nonconstant address cover raw output, teacher forcing, repetition, byte matches and all three answer controls. Native checks allow 0.00003 absolute error for cross-framework probability and entropy.
