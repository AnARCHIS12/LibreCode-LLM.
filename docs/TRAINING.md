# Training guide

## 1. Prepare source data

Only collect repositories whose licenses and terms have been reviewed. The scanner records repository identity, URL, immutable revision, declared license, relative path, and SHA-256. It does not determine whether a license is legally compatible; that remains a human review step.

Example:

```bash
librecode scan /srv/src/project data/raw/project.jsonl \
  --repository-id example/project \
  --repository-url https://example.invalid/project \
  --revision <full-commit-sha> \
  --license-id Apache-2.0
```

Do not scan build outputs, vendored dependencies, generated code, binaries, secrets, or personal data. The current scanner filters by extension and size; it is not a complete secret scanner or license auditor.

## 2. Train tokenizer and encode

```bash
python -c 'from pathlib import Path; from librecode.tokenizer.train import train_tokenizer; train_tokenizer(Path("data/raw/project.jsonl"), Path("artifacts/tokenizer"), 8192)'
librecode tokenize data/raw/project.jsonl artifacts/tokenizer/tokenizer.json data/tokenized/project.u32
```

The token stream is little-endian uint32 and is memory-mapped during training. Keep the tokenizer file with the dataset: token IDs are meaningful only with that exact tokenizer.

## 3. Run a small correctness experiment

Start with CPU and a tiny configuration to validate data flow:

```bash
librecode train --tokens data/tokenized/project.u32 --device cpu --steps 20
```

For GPU use, first validate the local PyTorch backend and device visibility. Do not assume that a working Vulkan inference stack means PyTorch training is supported.

## 4. Stop and resume

The trainer writes an atomic `checkpoints/latest.pt` checkpoint at each save interval and at normal exit. It includes model weights, optimizer state, step number, configuration metadata, and random-number-generator state.

Resume with:

```bash
librecode train --tokens data/tokenized/project.u32 --resume checkpoints/latest.pt --device cpu --steps 500
```

Here, `--steps 500` means 500 more optimizer steps, not a target total step. A hard power loss can lose work since the most recent checkpoint interval. For a short interval, lower `save_interval` in `configs/training.yaml`.

Only load checkpoint files created by your own trusted training runs. PyTorch checkpoint files can contain serialized Python objects.

## Current limitations

- No learning-rate scheduler yet; `warmup_steps` in the sample config is reserved and not currently applied.
- No train/validation evaluation loop yet.
- No packing-aware document boundaries or dataset sharding yet.
- No guaranteed AMD ROCm compatibility for the RX 7600.
- The tokenizer trainer is a Python API rather than a full CLI command.
- No quality benchmark has been run. A falling training loss alone does not demonstrate useful code generation.
