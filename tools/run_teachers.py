#!/usr/bin/env python3
"""Download and run each GGUF teacher sequentially through llama-server."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def wait_ready(endpoint: str, process: subprocess.Popen, timeout: int = 180) -> None:
    deadline = time.monotonic() + timeout
    health_url = endpoint.rstrip("/").removesuffix("/v1") + "/health"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited with status {process.returncode}")
        try:
            with urllib.request.urlopen(health_url, timeout=3):
                return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(2)
    raise TimeoutError(f"llama-server did not become ready: {health_url}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/teachers.yaml"))
    parser.add_argument("--tasks", type=Path, default=Path("data/tasks/systems.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/teacher_raw/pipeline.jsonl"))
    parser.add_argument("--llama-server", default=os.environ.get("LLAMA_SERVER") or shutil.which("llama-server"))
    parser.add_argument("--ctx-size", type=int, default=4096)
    parser.add_argument("--gpu-layers", type=int, default=99)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    if not args.llama_server:
        parser.error("llama-server not found. Install llama.cpp and set LLAMA_SERVER to its binary.")
    if not args.tasks.is_file():
        parser.error(f"Task file not found: {args.tasks}")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    teachers = [t for t in config.get("teachers", []) if t.get("enabled", True)]
    if not teachers:
        parser.error("No enabled teachers in configuration")

    subprocess.run([sys.executable, "tools/download_teachers.py", "--config", str(args.config)],
                   cwd=ROOT, check=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.unlink(missing_ok=True)

    for index, teacher in enumerate(teachers):
        model_path = ROOT / teacher.get("local_path", f"models/teachers/{teacher['name']}.gguf")
        if not model_path.is_file():
            raise SystemExit(f"Missing teacher model: {model_path}")
        endpoint = f"http://127.0.0.1:{args.port}/v1"
        command = [
            args.llama_server, "--model", str(model_path),
            "--host", "127.0.0.1", "--port", str(args.port),
            "--ctx-size", str(args.ctx_size), "--n-gpu-layers", str(args.gpu_layers),
            "--alias", teacher["name"],
        ]
        print("+", " ".join(command), flush=True)
        process = subprocess.Popen(command, cwd=ROOT)
        try:
            wait_ready(endpoint, process)
            temporary = dict(config)
            temporary["teachers"] = [dict(teacher, endpoint=endpoint, model=teacher["name"])]
            with tempfile.NamedTemporaryFile("w", suffix=".yaml", encoding="utf-8", delete=False) as handle:
                yaml.safe_dump(temporary, handle, sort_keys=False)
                temporary_config = Path(handle.name)
            try:
                subprocess.run([
                    sys.executable, "tools/generate_teacher_data.py",
                    "--config", str(temporary_config), "--tasks", str(args.tasks),
                    "--output", str(args.output), "--teacher", teacher["name"],
                ], cwd=ROOT, check=True)
            finally:
                temporary_config.unlink(missing_ok=True)
        finally:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if index + 1 < len(teachers):
            time.sleep(3)

    print(f"All teacher outputs saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
