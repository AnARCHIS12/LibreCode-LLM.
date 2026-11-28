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

## Automatic teacher setup (8 GB VRAM)

The project downloads two small GGUF coding teachers from Hugging Face and runs them **one after the other**, not concurrently:

- Qwen2.5-Coder 1.5B Instruct, Q4_K_M (about 1.12 GB), Apache-2.0 model card.
- DeepSeek-Coder 1.3B Instruct, Q4_K_M (about 0.81 GB), distributed as a GGUF conversion.

Install a local `llama-server` binary from llama.cpp and ensure it is on PATH (or set `LLAMA_SERVER` to its full path). Then run:

```bash
python tools/run_teachers.py
```

This downloads the configured files into `models/teachers/`, starts one local OpenAI-compatible server on 127.0.0.1:8080, generates the task responses, stops it, then repeats for the second model. You can download without generating data with:

```bash
python tools/download_teachers.py
```

The download script uses the Hugging Face Hub Python library and resumes/reuses existing files. Model files are not committed to Git. The model revisions currently use the Hugging Face `main` branch; for strict reproducibility, replace each `revision` with a reviewed immutable commit SHA.

**Licensing:** both entries deliberately remain `REVIEW_REQUIRED`. Check the original model license and the GGUF distributor's provenance/terms before changing this field. In particular, DeepSeek's model license includes use-based conditions; a GGUF conversion does not remove them. The training pipeline will not accept teacher records until the license field is explicitly reviewed. The generated examples are not automatically cleared for redistribution.

## Source corpus

No training corpus is bundled. Acquisition must respect each source repository's license and terms. Retain provenance metadata and review compatibility before redistribution. Add approved local checkouts, pinned commit SHAs and reviewed licenses to `configs/sources.yaml`.

## One-command hybrid pipeline

After configuring the source manifest and reviewing teacher model licenses, run the complete workflow:

```bash
python tools/run_pipeline.py --steps 10000
```

The pipeline automatically downloads both configured GGUF teachers, starts each one sequentially with `llama-server`, generates examples, stops each server, validates the generated code, then continues with provenance checks, deduplication, train/validation split, tokenizer training, student training, held-out loss evaluation and export. You can also download the models alone with `python tools/download_teachers.py`, or generate teacher data without starting training with `python tools/run_teachers.py`.

The pipeline requires at least 1,000,000 training tokens by default; `--allow-small-corpus` bypasses this gate for experiments only. This threshold is not a guarantee of coding ability: a genuinely useful from-scratch code model will need a much larger, diverse corpus and independent benchmarks. Check AMD GPU visibility with `python -c 'import torch; print(torch.cuda.is_available(), torch.version.hip)'`. The current held-out metric is next-token loss/perplexity, not a coding benchmark.

## Development

- Python 3.11+
- PyTorch 2.3+
- NumPy, PyYAML, Hugging Face tokenizers and huggingface_hub

Run tests with `pytest`. See [hardware notes](docs/HARDWARE.md), [data policy](docs/DATA_POLICY.md), [training guide](docs/TRAINING.md), and [roadmap](docs/ROADMAP.md).
