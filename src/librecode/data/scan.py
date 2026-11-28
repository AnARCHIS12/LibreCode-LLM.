"""Local source-tree scanner with explicit repository/license provenance."""

import hashlib
import json
from pathlib import Path


def scan_repository(
    root: Path,
    output: Path,
    allowed_extensions: set[str],
    *,
    repository_id: str,
    repository_url: str,
    revision: str,
    license_id: str,
    max_file_bytes: int = 1_048_576,
) -> int:
    """Write UTF-8 source records; provenance fields are mandatory by design."""
    if not all((repository_id, repository_url, revision, license_id)):
        raise ValueError("repository identity, URL, revision and license are required")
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
                source = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if "\x00" in source:
                continue
            record = {
                "repository_id": repository_id,
                "repository_url": repository_url,
                "revision": revision,
                "license_id": license_id,
                "path": path.relative_to(root).as_posix(),
                "sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
                "text": source,
            }
            dst.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count
