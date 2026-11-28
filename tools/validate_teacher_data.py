#!/usr/bin/env python3
"""Perform non-executing syntax/compile checks on generated code."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


def source_only(value: str) -> str:
    """Extract fenced code when a teacher ignored the code-only instruction."""
    matches = re.findall(r"```(?:[a-zA-Z0-9_+-]+)?\s*\n(.*?)\n```", value, re.S)
    return max(matches, key=len) if matches else value.strip()


def run(command: list[str], timeout: int = 60) -> tuple[str, str]:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "failed", "Compiler timed out"
    detail = (result.stdout + result.stderr).strip()
    return ("passed" if result.returncode == 0 else "failed", detail)


def validate(language: str, source: str, root: Path) -> tuple[str, str]:
    source = source_only(source)
    if language == "python":
        target = root / "candidate.py"
        target.write_text(source, encoding="utf-8")
        return run(["python", "-m", "py_compile", str(target)], 30)
    if language == "bash":
        if not shutil.which("bash"):
            return "skipped", "Bash not installed"
        target = root / "candidate.sh"
        target.write_text(source, encoding="utf-8")
        return run(["bash", "-n", str(target)], 30)
    if language in {"c", "cpp", "c++"}:
        compiler = shutil.which("cc" if language == "c" else "c++")
        if not compiler:
            return "skipped", "C/C++ compiler not installed"
        suffix = ".c" if language == "c" else ".cpp"
        target = root / ("candidate" + suffix)
        target.write_text(source, encoding="utf-8")
        return run([compiler, "-std=c11" if language == "c" else "-std=c++20", "-fsyntax-only", str(target)], 60)
    if language == "go":
        if not shutil.which("go"):
            return "skipped", "Go toolchain not installed"
        target = root / "candidate.go"
        target.write_text(source, encoding="utf-8")
        status, detail = run(["gofmt", "-w", str(target)], 30)
        if status != "passed":
            return status, detail
        return run(["go", "build", "-o", str(root / "candidate"), str(target)], 60)
    if language == "rust":
        if not shutil.which("rustc"):
            return "skipped", "Rust toolchain not installed"
        target = root / "candidate.rs"
        target.write_text(source, encoding="utf-8")
        return run(["rustc", "--edition=2021", "--crate-type=lib", str(target),
                    "-o", str(root / "candidate.rlib")], 60)
    return "skipped", f"No built-in compiler check for language: {language}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.input.open(encoding="utf-8") as source, args.report.open("w", encoding="utf-8") as report:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            with tempfile.TemporaryDirectory(prefix="librecode-check-") as temp:
                status, detail = validate(str(record.get("language", "unknown")),
                                          str(record.get("text", "")), Path(temp))
            report.write(json.dumps({
                "line": line_no, "task_id": record.get("task_id"),
                "teacher": record.get("teacher"), "model_id": record.get("model_id"),
                "language": record.get("language"), "status": status, "detail": detail,
            }, ensure_ascii=False) + "\n")
            print(f"line {line_no}: {status}")


if __name__ == "__main__":
    main()
