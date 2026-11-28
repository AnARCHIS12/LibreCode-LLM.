"""Local source-tree scanner. It does not download or silently license code."""

import hashlib
import json
from pathlib import Path


def scan_repository(root: Path, output: Path, allowed_extensions: set[str],
                    max_file_bytes: int = 1_048_576) -> int:
    root = root.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8") as dst:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            if path.suffix.lower() not in allowed_extensions:
                continue
            try:
                if path.stat().st_size > max_file_bytes:
                    continue
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if "\x00" in text:
                continue
            record = {
                "path": path.relative_to(root).as_posix(),
                "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "text": text,
            }
            dst.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count
