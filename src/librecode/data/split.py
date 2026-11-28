"""Deterministic split by repository, avoiding file-level leakage."""

import hashlib


def split_for_repository(repository_id: str, validation_percent: int = 2) -> str:
    if not 1 <= validation_percent <= 50:
        raise ValueError("validation_percent must be between 1 and 50")
    bucket = int(hashlib.sha256(repository_id.encode()).hexdigest()[:8], 16) % 100
    return "validation" if bucket < validation_percent else "train"
