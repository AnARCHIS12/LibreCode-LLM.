"""Memory-mapped token dataset and random next-token batches."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class TokenStream:
    def __init__(self, path: Path):
        if not path.is_file() or path.stat().st_size % 4:
            raise ValueError("Token file must exist and contain uint32 values")
        self.tokens = np.memmap(path, dtype="<u4", mode="r")
        if self.tokens.size < 3:
            raise ValueError("Token stream is too short")

    def batch(self, batch_size: int, sequence_length: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        if batch_size < 1 or sequence_length < 1:
            raise ValueError("batch_size and sequence_length must be positive")
        max_start = self.tokens.size - sequence_length - 1
        if max_start < 0:
            raise ValueError("Token stream is shorter than sequence_length + 1")
        starts = np.random.randint(0, max_start + 1, size=batch_size)
        x = np.stack([self.tokens[s:s + sequence_length] for s in starts]).astype(np.int64)
        y = np.stack([self.tokens[s + 1:s + sequence_length + 1] for s in starts]).astype(np.int64)
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
