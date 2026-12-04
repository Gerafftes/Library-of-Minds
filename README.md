<h1 align="center">Library of Minds</h1>

<p align="center">
  <a href="https://gerafftes.github.io/Library-of-Minds/"><img src="https://img.shields.io/badge/demo-GitHub%20Pages-32694e" alt="Demo on GitHub Pages"></a>
  <a href="docs/browser-engine.md"><img src="https://img.shields.io/badge/engine-Rust%20%2F%20WebAssembly-86551d" alt="Rust and WebAssembly engine"></a>
  <a href="docs/reference.md"><img src="https://img.shields.io/badge/reference-Python%203.12%2B-37688c" alt="Python 3.12+ reference app"></a>
</p>

<p align="center">Pick an address. Your browser uses it to build an untrained transformer. Run it twice with the same address, prompt and settings, and you get the same bytes. The Rust engine runs on your device through WebAssembly.</p>

<p align="center">
  <a href="https://gerafftes.github.io/Library-of-Minds/">Open the browser app</a> · <a href="https://gerafftes.github.io/Library-of-Minds/#/info">Info &amp; FAQ</a>
</p>

<p align="center">
  <img src="docs/app.png" width="520" alt="Explorer running model 226 with the prompt What is 2+2? and its weight heatmap">
</p>

## Try model 226

1. Open [model 226 in Explorer](https://gerafftes.github.io/Library-of-Minds/#/mind/v1/226). Enter `What is 2+2?` exactly as written.
2. Set **Tokens to generate** to **1**. Turn off **Valid UTF-8**.
3. Click **Run Mind**. The model returns `4` (hex `34`).

Try another sum with the same model. One correct byte is weak evidence of arithmetic ability.

## Explore the library

- **Explorer** builds each model from a 64-bit seed. Visit neighboring seeds, inspect a weight matrix or export the weights as Safetensors.
- **Complete Babel** stores the weights in the address itself. Its 108,288 bytes each hold one signed Q8 weight. Inspect their distribution, convert a seed model to Q8 or share a `.babel` address file. [Address format](docs/complete-babel.md)
- **Search** looks for a reply in either model space. Find exact matches or rank models by how likely they make your target. Share saved runs as JSON. [Search guide](docs/search-engine.md)
- **Research Lab** tests eight families of byte-level tasks. Change a few weights and compare the results. Run random search, structured sampling, hill climbing or evolution on the same tasks. [Benchmark guide](docs/intelligence-benchmark.md)

We tested character repetition on fresh prompts and symbols. Thirty selections produced 29 distinct winners. Each scored **0 out of 64** on the held-out tasks. [Results and experiment archives](docs/research-methodology.md)

## Run the browser app locally

From the repository root, use Rust 1.96 and Node.js 22.12 or later.

```bash
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.106 --locked
sh engine/build-wasm.sh
cd web && npm ci && npm run build && npm run preview
```

[Local browser app](http://127.0.0.1:4173/) · [Native Rust API and benchmarks](docs/browser-engine.md)

## Python reference app

The original Streamlit app uses PyTorch to run seed models on your CPU. It shows the output bytes beside a weight heatmap. After setup, it runs offline.

Use Python 3.12 or later. Allow about ten minutes for setup. We tested on Apple Silicon with Python 3.14.5.

```bash
git clone https://github.com/Gerafftes/Library-of-Minds.git
cd Library-of-Minds
```

Create and activate a virtual environment on macOS or Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

In Windows PowerShell, use these commands.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Then install the dependencies and start the app.

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

[Local Python app](http://127.0.0.1:8501) · [Model details and checkpoint format](docs/reference.md)

Run the Python tests from the repository root.

```bash
python -m unittest discover -s tests -v
```
