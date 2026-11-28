"""Minimal next-token training loop; accepts an already tokenized tensor."""

from pathlib import Path

import torch

from librecode.training.checkpoint import save_checkpoint


def train(model, token_ids: torch.Tensor, *, steps: int, batch_size: int = 1,
          accumulation: int = 1, learning_rate: float = 3e-4,
          checkpoint_dir: Path = Path("checkpoints"), save_interval: int = 500,
          device: str | None = None) -> None:
    if token_ids.ndim != 1 or token_ids.numel() < model.config.max_seq_len + 2:
        raise ValueError("token_ids must be 1-D and longer than max_seq_len + 1")
    if steps < 1 or accumulation < 1 or batch_size < 1:
        raise ValueError("steps, batch_size and accumulation must be positive")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).train()
    seq_len = model.config.max_seq_len
    max_start = token_ids.numel() - seq_len - 1
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.1)
    token_ids = token_ids.cpu()

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        last_loss = None
        for _ in range(accumulation):
            starts = torch.randint(0, max_start + 1, (batch_size,))
            x = torch.stack([token_ids[int(i):int(i) + seq_len] for i in starts]).to(device)
            y = torch.stack([token_ids[int(i) + 1:int(i) + seq_len + 1] for i in starts]).to(device)
            _, loss = model(x, y)
            (loss / accumulation).backward()
            last_loss = loss.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 10 == 0:
            print(f"step={step} loss={last_loss.item():.4f}")
        if save_interval > 0 and step % save_interval == 0:
            save_checkpoint(checkpoint_dir / f"step-{step}.pt", model, optimizer, step,
                            {"max_seq_len": seq_len})
