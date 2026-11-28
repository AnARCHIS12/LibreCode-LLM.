# LibreCode-LLM

An experimental code-only language model trained from scratch, with a design target of running and being developed on consumer hardware with 8 GB of VRAM.

**Repository status:** early development. The repository is private during initial development.

## Goals

- Train a causal decoder-only transformer from randomly initialized weights.
- Focus the training corpus on source code and build/configuration files.
- Support multiple systems and application languages.
- Keep dataset provenance, repository origin, and license metadata auditable.
- Provide a memory-conscious training path and quantized inference experiments.

## Hardware target

The first target is an AMD Radeon RX 7600 with 8 GB VRAM. Actual training support depends on the selected backend and must be validated on the target machine; Vulkan inference support does not imply Vulkan training support.

## Project status

The first milestone is a small, testable research implementation: model, tokenizer pipeline, dataset manifest format, training loop, and CPU-first tests. No claim of useful code-generation quality is made at this stage.

## Data and licensing

No training corpus is bundled in this repository. Dataset acquisition must respect each source repository's license and terms. Every collected source must retain provenance and license metadata. The project's own software license is intentionally **not selected yet**; contributions and redistribution terms will be documented after that decision.

## Development

Python 3.11 or newer is the initial target. See `pyproject.toml` and `docs/` as the implementation lands.
