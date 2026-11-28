# Roadmap

## Milestone 0 — reproducible foundation
- [x] Repository structure and project metadata
- [x] Small decoder-only model with RoPE, RMSNorm and SwiGLU
- [x] Local source scanner, exact deduplication and repository-level split helper
- [x] Byte-level BPE tokenizer training utility
- [x] Minimal next-token training loop and checkpoint format
- [ ] Run tests in CI and validate model parameter counts

## Milestone 1 — trustworthy data pipeline
- [ ] Repository manifest schema with license and revision fields
- [ ] Secret scanning and generated/vendor path exclusions
- [ ] Robust streaming tokenization and packed dataset format
- [ ] Train/validation dataset loader

## Milestone 2 — measured training
- [ ] PyTorch backend matrix for CPU and supported accelerators
- [ ] VRAM benchmark on the RX 7600
- [ ] Activation checkpointing, mixed precision and resume tests
- [ ] Learning-rate schedule and validation loss tracking

## Milestone 3 — evaluation and inference
- [ ] Code-focused held-out evaluation set
- [ ] Syntax/compile tests across supported languages
- [ ] Sampling controls and stop sequences
- [ ] Export/quantization experiments
