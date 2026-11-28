#!/usr/bin/env python3
"""Generate provenance-preserving code examples from local OpenAI-compatible teachers."""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


def post_chat(endpoint: str, model: str, prompt: str, *, temperature: float,
              max_tokens: int, timeout: int) -> str:
    url = endpoint.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": (
                "You are a systems-programming code generator. Return ONLY complete source code, "
                "with no Markdown fences, preamble or explanation. Use the requested language "
                "and standard library where possible. Include tests in the source when requested. "
                "Never claim code was tested unless it was."
            )},
            {"role": "user", "content": prompt},
        ],
    }
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("LIBRECODE_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result: dict[str, Any] = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Teacher request failed at {url}: {exc}") from exc
    try:
        content = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Unexpected chat-completions response from {url}") from exc
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError(f"Teacher returned empty content from {url}")
    return content.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/teachers.yaml"))
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--teacher", choices=("all", "qwen-coder", "deepseek-coder"),
                        default="all")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    generation = config.get("generation", {})
    teachers = [t for t in config.get("teachers", []) if t.get("enabled", True)]
    if args.teacher != "all":
        teachers = [t for t in teachers if t.get("name") == args.teacher]
    if not teachers:
        parser.error("No enabled teacher matches the requested selection")

    tasks = []
    with args.tasks.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                task = json.loads(line)
                if not isinstance(task.get("prompt"), str) or not task["prompt"].strip():
                    raise ValueError(f"Task at line {line_no} needs a non-empty prompt")
                tasks.append(task)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.output.open("a", encoding="utf-8") as output:
        for teacher in teachers:
            model = str(teacher.get("model", ""))
            if not model or model.startswith("SET_"):
                raise ValueError(f"Set the exact local model ID for {teacher.get('name')}")
            for task in tasks:
                code = post_chat(
                    str(teacher["endpoint"]), model, task["prompt"],
                    temperature=float(generation.get("temperature", 0.2)),
                    max_tokens=int(generation.get("max_tokens", 1200)),
                    timeout=int(generation.get("timeout_seconds", 180)),
                )
                record = {
                    "text": code,
                    "record_type": "teacher_generated_code",
                    "task_id": task.get("task_id"),
                    "language": task.get("language", "unknown"),
                    "prompt": task["prompt"],
                    "teacher": teacher.get("name"),
                    "teacher_family": teacher.get("family"),
                    "model_id": model,
                    "endpoint": teacher["endpoint"],
                    "declared_model_license": teacher.get("license_id", "REVIEW_REQUIRED"),
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                }
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                output.flush()
                count += 1
                print(f"saved {teacher.get('name')} / {task.get('task_id', 'task')}",
                      flush=True)
                time.sleep(0.1)
    print(f"Wrote {count} teacher records to {args.output}")


if __name__ == "__main__":
    main()
