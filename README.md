<h1 align="center">Library of Minds</h1>

<p align="center">
  <a href="https://gerafftes.github.io/Library-of-Minds/"><img src="https://img.shields.io/badge/demo-GitHub%20Pages-32694e" alt="Demo on GitHub Pages"></a>
  <a href="docs/browser-engine.md"><img src="https://img.shields.io/badge/engine-Rust%20%2F%20WebAssembly-86551d" alt="Rust and WebAssembly engine"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-Apache--2.0-32694e" alt="Code under Apache 2.0"></a>
  <a href="docs/LICENSE.md"><img src="https://img.shields.io/badge/research-CC%20BY%204.0-86551d" alt="Research under CC BY 4.0"></a>
</p>

<p align="center">Pick an address to run a <strong>Generative Untrained Transformer (GUT)</strong> in your browser. The Rust engine runs locally through WebAssembly and generates one byte at a time.</p>

<p align="center">
  <a href="https://gerafftes.github.io/Library-of-Minds/">Open the browser app</a> · <a href="https://youtu.be/ii8OUOQt9NQ">Watch the explainer video</a> · <a href="https://gerafftes.github.io/Library-of-Minds/#/info">Info &amp; FAQ</a>
</p>

<p align="center">
  <img src="docs/app.png" width="520" alt="Explorer running model 226 with the prompt What is 2+2? and its weight heatmap">
</p>

## About

In Jorge Luis Borges’s *The Library of Babel*, books contain every possible arrangement of symbols across a fixed number of pages. Here each book is a small transformer. The architecture stays the same and the weights vary. Can we find a model that still gets the answer right when we give it a new problem?

## Try model 226

1. Open [model 226 in Explorer](https://gerafftes.github.io/Library-of-Minds/#/mind/v1/226). Enter `What is 2+2?` exactly as written.
2. Set **Tokens to generate** to **1**. Turn off **Valid UTF-8**.
3. Click **Run Mind**. The model returns `4` (hex `34`).

Under **Top 5 predictions**, `4` leads with 1.243% of the probability across all 256 bytes. The next choices are `E` (1.202%), `y` (1.167%) and `j` (1.164%). For longer outputs, select a byte position to see its alternatives.

Change the second `2` to `1`. The same model replies `j`. Restore the original sum and add a space before the question mark (`What is 2+2 ?`). Now it replies `y`. We can find a model that gives a known answer. Testing a skill takes fresh examples.

## How it works

- **Explorer** generates the weights from a 64-bit seed. The same seed, prompt and settings reproduce the same bytes. Inspect a weight matrix or export the weights as Safetensors.
- **Complete Babel** stores one byte per weight. Every combination of 108,288 signed 8-bit weights in this Q8 format has an address. You can convert a trained model to Q8 and share its address as a `.babel` file. [Address format](docs/complete-babel.md)
- **Search** looks for a reply in either model space. Find exact matches or rank models by how likely they make your target. Share saved runs as JSON. [Search guide](docs/search-engine.md)
- **Research Lab** tests eight families of byte-level tasks. Change a few weights and compare the results. Run random search, structured sampling, hill climbing or evolution on the same tasks. [Benchmark guide](docs/intelligence-benchmark.md)

## Latest findings · Phase 7.5

Given `aA` and `bB`, can the model return `A` for `a` and `B` for `b`, even when the records swap places? We trained six pairs of models. One in each pair practiced copying a marked character first. The other trained directly on retrieval.

Each model answered about half the individual questions correctly, yet **each solved 0 of 12,288 complete cases** in both FP32 and Q8. A complete case requires both answers in both orders. The proposed curriculum search is on hold. [Reference results and replay](docs/phase-7.5-reference.md) · [Search draft](docs/phase-7.5-curriculum-plan.md)

## Research progress

| Phase | Result |
| --- | --- |
| 1–4 | Built the [browser engine](docs/browser-engine.md), [answer search](docs/search-engine.md) and [full Q8 address space](docs/complete-babel.md). |
| 5 | All 29 distinct search winners scored 0/64 on held-out character repetition. [Study and archives](docs/research-methodology.md) |
| 6 | Five trained Q8 models solved tasks within their training distributions. All 20 search finalists fell short on independent tests. [Guided discovery](docs/guided-discovery.md) |
| 7.1 | With a frozen random core and trained input and output layers, all six models solved every retrieval pair in the original order and zero after the swap. [Reproduction](docs/frozen-core-reproduction.md) |
| 7.2 | Freezing the core gave no search advantage at the tested budgets. [Frozen Core Search](docs/frozen-core-search.md) |
| 7.3 | Random Search covered more Behavioral Atlas cells than MAP-Elites in 36/36 paired runs at 99,984 logit evaluations. [Atlas study](docs/results/phase7-3/report.md) |
| 7.4 | None of 48 search finalists passed a held-out test bank. A fully trained Character Selection reference passed three of seven. [Findings](https://github.com/Gerafftes/Library-of-Minds/blob/phase-7.4/docs/phase-7.4-report.md) · [Replay](https://github.com/Gerafftes/Library-of-Minds/blob/phase-7.4/docs/phase-7.4-reproduction.md) |
| 7.5 | When only the query changed, the Q8 models repeated their answer in 99.76% of pairs after copying practice and 100% after direct training. [Error analysis](docs/phase-7.5-reference.md#where-retrieval-broke-down) |

[Documentation by phase](docs/README.md) · [Papers and discussion](docs/references.md)

## Run the browser app locally

From the repository root, use Rust 1.96 and Node.js 22.12 or later.

```bash
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.106 --locked
sh scripts/build-wasm.sh
cd web && npm ci && npm run build && npm run preview
```

[Local browser app](http://127.0.0.1:4173/) · [Test commands](docs/browser-engine.md#tests)

## Repository layout

- [`crates/mind-engine/`](crates/mind-engine/) is the Rust and WebAssembly crate, with its source, integration tests, and runnable examples.
- [`web/`](web/) contains the TypeScript browser app, browser tests, and benchmarks.
- [`scripts/`](scripts/) contains the WebAssembly build and [research archive download](docs/README.md#research-archives) scripts.
- [`tests/`](tests/) contains cross-language checks, shared fixtures, and Python reference tools.
- [`docs/`](docs/README.md) contains guides, research protocols, and published results.

## Citation

If you use Library of Minds in your research, please cite the software using
[CITATION.cff](CITATION.cff) and include the commit or release you used.
For a specific experiment, also link to its [phase report](docs/README.md).

## Licenses

- [Apache 2.0](LICENSE) covers the project's code and its own published model checkpoints.
- [CC BY 4.0](docs/LICENSE.md) covers the original documentation, figures and research data. The [reuse guide](docs/LICENSE.md) explains mixed archives and gives an attribution example.
- [Third-party components](THIRD_PARTY_NOTICES.md) keep their own terms. The project licenses exclude videos, logos and trademark rights.
