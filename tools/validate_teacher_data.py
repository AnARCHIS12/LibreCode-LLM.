#!/usr/bin/env python3
"""Run basic syntax/compile checks on teacher-generated records in an isolated temp dir."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path


def validate(language: str, source: str, root: Path) -> tuple[str, str]:
    if language == "python":
        target = root / "candidate.py"
        target.write_text(source, encoding="utf-8")
        result = subprocess.run(
            ["python", "-m", "py_compile", str(target)],
            capture_output=True, text=True, timeout=30,
        )
        return ("passed" if result.returncode == 0 else "failed",
                result.stderr.strip())
    if language == "go":
        if not shutil.which("go"):
            return "skipped", "Go toolchain not installed"
        target = root / "candidate.go"
        target.write_text(source, encoding="utf-8")
        result = subprocess.run(
            ["gofmt", "-w", str(target)], capture_output=True, text=True, timeout=30
        )
        if result.returncode:
            return "failed", result.stderr.strip()
        result = subprocess.run(
            ["go", "test", str(target)], cwd=root, capture_output=True,
            text=True, timeout=60,
        )
        return ("passed" if result.returncode == 0 else "failed",
                (result.stdout + result.stderr).strip())
    if language == "rust":
        if not shutil.which("rustc"):
            return "skipped", "Rust toolchain not installed"
        target = root / "candidate.rs"
        target.write_text(source, encoding="utf-8")
        result = subprocess.run(
            ["rustc", "--edition=2021", "--crate-type=lib", str(target),
             "-o", str(root / "candidate.rlib")],
            capture_output=True, text=True, timeout=60,
        )
        return ("passed" if result.returncode == 0 else "failed",
                (result.stdout + result.stderr).strip())
    return "skipped", f"No built-in validator for language: {language}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.input.open(encoding="utf-8") as source, args.report.open(
        "w", encoding="utf-8"
    ) as report:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            with tempfile.TemporaryDirectory(prefix="librecode-check-") as temp:
                status, detail = validate(
                    str(record.get("language", "unknown")),
                    str(record.get("text", "")), Path(temp)
                )
            report.write(json.dumps({
                "line": line_no, "task_id": record.get("task_id"),
                "teacher": record.get("teacher"), "model_id": record.get("model_id"),
                "language": record.get("language"), "status": status, "detail": detail,
            }, ensure_ascii=False) + "\n")
            print(f"line {line_no}: {status}")


if __name__ == "__main__":
    main()
