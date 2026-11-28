#!/usr/bin/env python3
"""Scan explicitly approved, pinned local Git checkouts into a provenance-rich JSONL corpus."""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import yaml

from librecode.data.scan import scan_repository


DEFAULT_EXTENSIONS = {
    ".c", ".h", ".cc", ".cpp", ".hpp", ".rs", ".go", ".py", ".sh",
    ".toml", ".yaml", ".yml", ".json", ".proto", ".conf", ".ini", ".cmake",
}


def git_value(path: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(path), *args], check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/sources.yaml"))
    parser.add_argument("--output", type=Path, default=Path("data/raw/sources.jsonl"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    repositories = [item for item in config.get("repositories", []) if item.get("enabled", True)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as merged:
            for item in repositories:
                path = Path(item["path"]).expanduser().resolve()
                if not path.is_dir():
                    raise SystemExit(f"Repository checkout does not exist: {path}")
                expected = str(item.get("revision", ""))
                license_id = str(item.get("license_id", "REVIEW_REQUIRED"))
                if not expected or license_id.upper() in {"REVIEW_REQUIRED", "UNKNOWN", "NONE"}:
                    raise SystemExit(f"Review revision and license for {item.get('repository_id')}")
                actual = git_value(path, "rev-parse", "HEAD")
                if actual != expected:
                    raise SystemExit(
                        f"{item['repository_id']}: HEAD {actual} differs from pinned {expected}"
                    )
                dirty = git_value(path, "status", "--porcelain")
                if dirty:
                    raise SystemExit(f"{item['repository_id']}: working tree is not clean")
                one = temporary.with_name(temporary.stem + ".one.jsonl")
                count = scan_repository(
                    path, one, set(item.get("extensions", DEFAULT_EXTENSIONS)),
                    repository_id=str(item["repository_id"]),
                    repository_url=str(item["repository_url"]),
                    revision=expected,
                    license_id=license_id,
                    max_file_bytes=int(item.get("max_file_bytes", 1_048_576)),
                )
                merged.write(one.read_text(encoding="utf-8"))
                one.unlink(missing_ok=True)
                total += count
                print(f"{item['repository_id']}: scanned {count} files")
        temporary.replace(args.output)
    except Exception:
        temporary.unlink(missing_ok=True)
        temporary.with_name(temporary.stem + ".one.jsonl").unlink(missing_ok=True)
        raise
    print(f"Collected {total} source files into {args.output}")


if __name__ == "__main__":
    main()
