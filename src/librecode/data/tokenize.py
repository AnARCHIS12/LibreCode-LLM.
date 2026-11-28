"""Convert a scanned JSONL corpus into a compact uint32 token stream."""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Iterable


def iter_corpus_texts(path: Path) -> Iterable[str]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                text = record["text"]
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise ValueError(f"Invalid corpus record at line {line_number}") from exc
            if not isinstance(text, str):
                raise ValueError(f"Record text must be a string at line {line_number}")
            yield text


def encode_corpus(corpus: Path, tokenizer_path: Path, output_path: Path) -> int:
    """Encode JSONL records to little-endian uint32 IDs; return token count."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        with temporary.open("wb") as out:
            for text in iter_corpus_texts(corpus):
                ids = tokenizer.encode(text).ids
                if ids:
                    out.write(struct.pack(f"<{len(ids)}I", *ids))
                    count += len(ids)
        temporary.replace(output_path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    if count == 0:
        output_path.unlink(missing_ok=True)
        raise ValueError("The corpus produced no tokens")
    return count
