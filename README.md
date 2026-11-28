# LibreCode-LLM

An experimental code-only language model trained from scratch, designed around auditable source data and incremental development on consumer hardware.

**Repository status:** early research prototype. The repository is private during initial development.

## Goals

- Train a causal decoder-only Transformer from randomly initialized weights.
- Focus the corpus on source code and build/configuration files.
- Keep source repository, immutable revision, file hash, and declared license metadata.
- Support interrupted training through atomic checkpoints and resume.
- Validate on CPU first; test AMD GPU training separately before claiming RX 7600 support.

## Current implementation

- Local source scanner writes provenance-rich JSONL records.
- Byte-level BPE tokenizer training.
- JSONL-to-uint32 token stream conversion.
- Memory-mapped random next-token batches.
- Decoder-only Transformer with RoPE, RMSNorm, SwiGLU, and tied input/output embeddings.
- Training loop with gradient accumulation, optional autocast, periodic checkpoints, and resume.
- CPU-oriented unit tests and GitHub Actions test workflow.

This is infrastructure, not yet a capable coding assistant. No model has been trained and no code-generation quality is claimed.

## Hardware target

Initial target: AMD Radeon RX 7600 with 8 GB VRAM and 32 GB system RAM. PyTorch ROCm support for the exact GPU/OS combination must be verified locally. Vulkan inference support does not imply Vulkan training support. CPU mode is available for correctness tests, not intended for practical large-scale training.

## Quick start

Create an environment and install the project:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Scan a local source repository. Use an immutable commit hash and verify the license before including it:

```bash
librecode scan /path/to/source data/raw/source.jsonl \
  --repository-id owner/project \
  --repository-url https://github.com/owner/project \
  --revision FULL_COMMIT_SHA \
  --license-id MIT
```

Train a tokenizer on the collected corpus:

```bash
python -m librecode.tokenizer.train
```

The tokenizer module currently exposes a Python function; call it with an explicit corpus and output directory:

```bash
python -c 'from pathlib import Path; from librecode.tokenizer.train import train_tokenizer; train_tokenizer(Path("data/raw/source.jsonl"), Path("artifacts/tokenizer"), 8192)'
```

Encode the corpus and train:

```bash
librecode tokenize data/raw/source.jsonl artifacts/tokenizer/tokenizer.json data/tokenized/train.u32
librecode train --tokens data/tokenized/train.u32 --device cpu
```

Resume from the last checkpoint after stopping the process or powering off:

```bash
librecode train --tokens data/tokenized/train.u32 --resume checkpoints/latest.pt --device cpu
```

The `--steps` option means additional optimizer steps for that run. Checkpoints are written to `checkpoints/latest.pt`; preserve that file and the exact tokenizer/corpus/config used for reproducibility.

## Data and licensing

No training corpus is bundled. Acquisition must respect each source repository's license and terms. Retain provenance metadata and review compatibility before redistribution. The project's own software license is intentionally **not selected yet**.

## Development

- Python 3.11+
- PyTorch 2.3+
- NumPy, PyYAML, Hugging Face tokenizers

Run tests with `pytest`. See [hardware notes](docs/HARDWARE.md), [data policy](docs/DATA_POLICY.md), [training guide](docs/TRAINING.md), and [roadmap](docs/ROADMAP.md).
