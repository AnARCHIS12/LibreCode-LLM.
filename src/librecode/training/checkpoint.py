from pathlib import Path

import torch


def save_checkpoint(path: Path, model, optimizer, step: int, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"step": step, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "config": config}, path)


def load_checkpoint(path: Path, model, optimizer=None, map_location="cpu") -> int:
    state = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(state["model"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
    return int(state["step"])
