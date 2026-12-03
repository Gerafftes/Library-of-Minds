<h1 align="center">Library of Minds</h1>

<p align="center">
  <a href="https://www.python.org/downloads/"><img alt="Python 3.12 or later" src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&amp;logoColor=white"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch CPU inference" src="https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&amp;logoColor=white"></a>
  <a href="https://streamlit.io/"><img alt="Streamlit interface" src="https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&amp;logoColor=white"></a>
  <a href="https://github.com/safetensors/safetensors"><img alt="Safetensors weight export" src="https://img.shields.io/badge/Export-Safetensors-3E6687"></a>
</p>

## About

Library of Minds turns 64-bit addresses into untrained Transformers that run on a CPU. The idea comes from Jorge Luis Borges' *The Library of Babel*.

## Installation

Open a terminal with Python 3.12 or later. Run each step in the same terminal. Allow about 10 minutes for the first setup, depending on the download speed.

The app needs a PyTorch wheel for your platform. Tested on macOS (Apple Silicon) with Python 3.14.5.

### 1. Get the project

If you already have the project, open its folder in your terminal and start at step 2. To get a copy, run this block.

```bash
git clone https://github.com/Gerafftes/Library-of-Minds.git
cd Library-of-Minds
```

### 2. Activate a virtual environment

**macOS and Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start Streamlit

```bash
streamlit run app.py
```

### 5. Open the app

Open the local app and click **Run Mind** for your first output. The app runs offline after installation. [Open Library of Minds](http://127.0.0.1:8501)

## Use the app

### Choose an address

Enter an address from `0` through `18446744073709551615`. For hex, use the `0x` prefix, as in `0xffffffffffffffff`. Press Enter to load it.

**Random Mind** picks an address. **Previous Mind** and **Next Mind** move one address and run inference. They wrap at either end of the address space.

### Generate text

Enter a prompt and click **Run Mind**. The app shows the text preview and the raw bytes in hex. The preview displays `�` for invalid UTF-8.

Enable **Valid UTF-8** to generate complete UTF-8 characters within the selected byte count.

### Inspect and export weights

Select a weight matrix. Hover over the heatmap to see a value, or drag across a region to zoom in. The parameter count and SHA-256 hash appear above the chart.

Click **Export Weights** to download a `.safetensors` file with the address, hash, and tensors. Export uses the Rust library [Safetensors](https://github.com/safetensors/safetensors).

## Model and reproducibility

### Architecture

The model has two causal Transformer blocks with four attention heads each. The embedding dimension is 64 and the feedforward dimension is 128. Dropout is zero.

There are 256 byte tokens, 128 context positions, and 108,288 trainable parameters. Token embeddings, position embeddings, and the output head have separate weights.

### Weight initialization

NumPy's PCG64 uses all 64 bits of the address. Embedding weights start with a normal distribution with mean 0 and standard deviation 0.02. Projection matrices use Xavier uniform. Biases start at 0 and LayerNorm scales at 1.

In the same software environment, an address reproduces its weights. The hash covers parameter names, shapes, data types, and values. Direct dependencies are pinned in `requirements.txt`.

### Decoding

The generator encodes the prompt as UTF-8. It sees up to 128 recent bytes and picks the highest-scoring allowed byte at each step. An empty prompt starts with `00`.

The same model, prompt, and decoding settings produce the same bytes in the same environment. Random weights usually produce meaningless output.

### Address space

The seeds cover a small part of the weight space. A full Babel version would assign a reversible address to every quantized weight combination.

## Load an export

```python
from safetensors import safe_open

from generator import hash_weights
from model import create_model

with safe_open("mind-0000000000000000.safetensors", framework="pt", device="cpu") as file:
    metadata = file.metadata()
    model = create_model(metadata["address"])
    model.load_state_dict({name: file.get_tensor(name) for name in file.keys()})

assert hash_weights(model) == metadata["sha256"]
```

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests check weight hashes and output across processes. They also cover the upper address bits, causal masking, UTF-8 decoding, and the context window. Other tests verify exported weights and heatmap values.
