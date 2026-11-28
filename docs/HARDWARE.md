# Hardware and memory strategy

The initial target is an AMD Radeon RX 7600 (8 GB VRAM), but the project must not confuse inference compatibility with training compatibility.

- CPU is the reference path for unit tests and correctness.
- CUDA is used automatically only when PyTorch reports it available.
- AMD acceleration requires a separately validated PyTorch/ROCm environment for the exact GPU, driver, kernel, and distribution combination.
- llama.cpp Vulkan inference is a separate deployment path; it does not provide a PyTorch training backend.
- Start with a tiny model and sequence length. Measure peak allocated/reserved VRAM before increasing width, depth, context, or batch size.
- Use gradient accumulation and activation checkpointing as later optimizations; neither makes an unsupported backend work.

No specific training throughput or model quality is promised by the current prototype.
