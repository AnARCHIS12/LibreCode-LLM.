"""Resumable next-token training loop for a flat token stream."""
from __future__ import annotations

import time
from pathlib import Path

import torch

from librecode.data.dataset import TokenStream
from librecode.training.checkpoint import load_checkpoint, save_checkpoint


def train(
    model,
    token_ids: torch.Tensor | TokenStream,
    *,
    steps: int,
    batch_size: int = 1,
    accumulation: int = 1,
    learning_rate: float = 3e-4,
    weight_decay: float = 0.1,
    checkpoint_dir: Path = Path("checkpoints"),
    save_interval: int = 500,
    device: str | None = None,
    resume: Path | None = None,
    precision: str = "fp32",
    log_interval: int = 10,
) -> int:
    if steps < 1 or accumulation < 1 or batch_size < 1:
        raise ValueError("steps, accumulation and batch_size must be positive")
    if save_interval < 0 or log_interval < 1:
        raise ValueError("save_interval must be >= 0 and log_interval >= 1")
    if precision not in {"fp32", "bf16", "fp16"}:
        raise ValueError("precision must be fp32, bf16 or fp16")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if precision != "fp32" and device == "cpu" and precision == "fp16":
        raise ValueError("fp16 training on CPU is not supported by this trainer")
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    start_step = load_checkpoint(resume, model, optimizer, map_location=device) if resume else 0
    seq_len = model.config.max_seq_len
    stream = token_ids if isinstance(token_ids, TokenStream) else None
    if stream is None:
        if token_ids.ndim != 1 or token_ids.numel() < seq_len + 2:
            raise ValueError("token_ids must be 1-D and longer than max_seq_len + 1")
        token_ids = token_ids.cpu()

    autocast_dtype = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]
    scaler = torch.amp.GradScaler("cuda", enabled=(precision == "fp16" and device.startswith("cuda")))
    last_step = start_step
    for step in range(start_step + 1, start_step + steps + 1):
        started = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for _ in range(accumulation):
            if stream is not None:
                x, y = stream.batch(batch_size, seq_len, device)
            else:
                max_start = token_ids.numel() - seq_len - 1
                starts = torch.randint(0, max_start + 1, (batch_size,))
                x = torch.stack([token_ids[int(i):int(i) + seq_len] for i in starts]).to(device)
                y = torch.stack([token_ids[int(i) + 1:int(i) + seq_len + 1] for i in starts]).to(device)
            with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu",
                                dtype=autocast_dtype, enabled=autocast_dtype is not None):
                _, loss = model(x, y)
            scaler.scale(loss / accumulation).backward()
            losses.append(loss.detach())
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        last_step = step
        if step % log_interval == 0:
            mean_loss = torch.stack(losses).mean().item()
            elapsed = time.monotonic() - started
            print(f"step={step} loss={mean_loss:.4f} step_seconds={elapsed:.2f}", flush=True)
        if save_interval > 0 and step % save_interval == 0:
            save_checkpoint(checkpoint_dir / "latest.pt", model, optimizer, step,
                            {"max_seq_len": seq_len, "precision": precision})
    save_checkpoint(checkpoint_dir / "latest.pt", model, optimizer, last_step,
                    {"max_seq_len": seq_len, "precision": precision})
    return last_step
