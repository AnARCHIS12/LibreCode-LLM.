"""Exact-content deduplication for JSONL source records."""

import hashlib
import json
from pathlib import Path


def deduplicate_jsonl(source: Path, destination: Path) -> tuple[int, int]:
    seen: set[str] = set()
    total = kept = 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open(encoding="utf-8") as src, destination.open("w", encoding="utf-8") as dst:
        for line in src:
            total += 1
            row = json.loads(line)
            digest = hashlib.sha256(row["text"].encode("utf-8")).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            row["sha256"] = digest
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")
            kept += 1
    return total, kept
