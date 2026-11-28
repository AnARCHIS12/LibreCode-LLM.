#!/usr/bin/env python3
"""Download the pinned GGUF teacher files declared in configs/teachers.yaml."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/teachers.yaml"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    downloaded = []
    for teacher in config.get("teachers", []):
        if not teacher.get("enabled", True):
            continue
        repo_id = teacher.get("hf_repo")
        filename = teacher.get("hf_file")
        revision = teacher.get("revision", "main")
        if not repo_id or not filename:
            raise SystemExit(f"{teacher.get('name')}: hf_repo and hf_file are required")
        destination = ROOT / teacher.get("local_path", f"models/teachers/{teacher['name']}.gguf")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.is_file() and destination.stat().st_size > 1024 * 1024:
            print(f"Already present: {destination} ({destination.stat().st_size:,} bytes)")
            downloaded.append(destination)
            continue
        print(f"Downloading {repo_id}/{filename} (revision={revision})")
        cached = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            local_dir=destination.parent,
        )
        cached_path = Path(cached)
        if cached_path.resolve() != destination.resolve():
            cached_path.replace(destination)
        if not destination.is_file() or destination.stat().st_size < 1024 * 1024:
            raise SystemExit(f"Download verification failed: {destination}")
        print(f"Ready: {destination} ({destination.stat().st_size:,} bytes)")
        downloaded.append(destination)
    print(f"Teacher models ready: {len(downloaded)}")


if __name__ == "__main__":
    main()
