#!/usr/bin/env python3
"""Run the complete local hybrid data -> train -> evaluate -> export pipeline."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def execute(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
                if not isinstance(row.get("text"), str) or not row["text"].strip():
                    raise ValueError(f"{path}:{line_no}: missing non-empty text")
                rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-corpus", type=Path,
                        help="Reviewed source JSONL; omit to use configs/sources.yaml")
    parser.add_argument("--source-manifest", type=Path, default=Path("configs/sources.yaml"))
    parser.add_argument("--tasks", type=Path, default=Path("data/tasks/systems.jsonl"))
    parser.add_argument("--teacher-config", type=Path, default=Path("configs/teachers.yaml"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model-8gb.yaml"))
    parser.add_argument("--training-config", type=Path, default=Path("configs/training.yaml"))
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--minimum-training-tokens", type=int, default=1_000_000)
    parser.add_argument("--allow-small-corpus", action="store_true",
                        help="bypass the minimum-token quality gate for experiments only")
    parser.add_argument("--device", default=None, help="cpu or cuda; backend must be tested")
    parser.add_argument("--skip-teachers", action="store_true")
    parser.add_argument("--reuse-teacher-data", action="store_true",
                        help="reuse previously generated teacher JSONL and validation report")
    parser.add_argument("--resume", type=Path, default=None,
                        help="resume training from an existing trusted checkpoint")
    parser.add_argument("--keep-unvalidated", action="store_true",
                        help="include skipped compiler checks (not recommended)")
    parser.add_argument("--validation-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    if not 0.01 <= args.validation_ratio <= 0.5:
        parser.error("--validation-ratio must be between 0.01 and 0.5")
    if args.minimum_training_tokens < 1:
        parser.error("--minimum-training-tokens must be positive")
    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("PyTorch cannot see a CUDA/ROCm-compatible GPU; verify the installed backend.")
    if args.device is None and not torch.cuda.is_available():
        parser.error(
            "No PyTorch GPU backend detected. For a small CPU smoke test, explicitly use "
            "--device cpu --model-config configs/model.yaml --steps 20."
        )
    if args.reuse_teacher_data and args.skip_teachers:
        parser.error("--reuse-teacher-data cannot be combined with --skip-teachers")
    if args.source_corpus is None and args.skip_teachers and not args.source_manifest.is_file():
        parser.error("Provide --source-corpus or a source manifest")
    if args.source_corpus is not None and not args.source_corpus.is_file():
        parser.error(f"Source corpus not found: {args.source_corpus}")
    if not args.skip_teachers and not args.reuse_teacher_data and not args.tasks.is_file():
        parser.error(f"Task file not found: {args.tasks}")

    data_dir = ROOT / "data"
    raw_dir = data_dir / "teacher_raw"
    processed_dir = data_dir / "processed"
    token_dir = data_dir / "tokenized"
    artifact_dir = ROOT / "artifacts"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    token_dir.mkdir(parents=True, exist_ok=True)
    source_corpus = args.source_corpus
    if source_corpus is None and args.source_manifest.is_file():
        collected_sources = data_dir / "raw" / "sources.jsonl"
        execute([sys.executable, "tools/collect_sources.py",
                 "--config", str(args.source_manifest), "--output", str(collected_sources)])
        if collected_sources.is_file() and collected_sources.stat().st_size:
            source_corpus = collected_sources

    teacher_raw = raw_dir / "pipeline.jsonl"
    validation_report = raw_dir / "pipeline.validation.jsonl"
    if not args.skip_teachers:
        if args.reuse_teacher_data:
            if not teacher_raw.is_file() or not validation_report.is_file():
                raise SystemExit("No reusable teacher data and validation report found.")
        else:
            teacher_raw.unlink(missing_ok=True)
            execute([sys.executable, "tools/generate_teacher_data.py",
                     "--config", str(args.teacher_config), "--tasks", str(args.tasks),
                     "--output", str(teacher_raw)])
            execute([sys.executable, "tools/validate_teacher_data.py", str(teacher_raw),
                     "--report", str(validation_report)])

    combined: list[dict] = []
    if source_corpus is not None:
        source_rows = read_jsonl(source_corpus)
        required_provenance = ("repository_id", "repository_url", "revision", "license_id")
        for index, row in enumerate(source_rows, 1):
            missing = [key for key in required_provenance if not row.get(key)]
            if missing:
                raise SystemExit(
                    f"Source record {index} lacks provenance fields: {', '.join(missing)}"
                )
            if str(row.get("license_id", "")).upper() in {"REVIEW_REQUIRED", "UNKNOWN", "NONE"}:
                raise SystemExit(f"Source record {index} has unreviewed license metadata")
        combined.extend(source_rows)

    accepted_teacher = 0
    if not args.skip_teachers:
        statuses = {}
        with validation_report.open(encoding="utf-8") as report:
            for line in report:
                if not line.strip():
                    continue
                result = json.loads(line)
                statuses[result["line"]] = result["status"]
        for line_no, record in enumerate(read_jsonl(teacher_raw), 1):
            status = statuses.get(line_no, "missing")
            license_id = str(record.get("declared_model_license", "REVIEW_REQUIRED"))
            if license_id == "REVIEW_REQUIRED":
                print(f"rejecting teacher record {line_no}: model license not reviewed")
                continue
            if status == "passed" or (args.keep_unvalidated and status == "skipped"):
                matches = re.findall(r"```(?:[a-zA-Z0-9_+-]+)?\s*\n(.*?)\n```", record["text"], re.S)
                if matches:
                    record["text"] = max(matches, key=len).strip()
                record["validation_status"] = status
                combined.append(record)
                accepted_teacher += 1
    if not combined:
        raise SystemExit("No usable records. Supply a source corpus or valid teacher outputs.")

    # Stable deduplication by content hash prevents repeated prompts bloating the corpus.
    deduplicated = []
    seen = set()
    for row in combined:
        digest = hashlib.sha256(row["text"].encode("utf-8")).hexdigest()
        if digest not in seen:
            seen.add(digest)
            row.setdefault("sha256", digest)
            deduplicated.append(row)
    combined = deduplicated
    if len(combined) < 2:
        raise SystemExit("At least two distinct records are needed for train/validation split.")

    # Keep outputs for the same teacher task and files from the same repository together.
    groups: dict[str, list[dict]] = {}
    for index, row in enumerate(combined):
        if row.get("task_id"):
            group_id = "task:" + str(row["task_id"])
        elif row.get("repository_id"):
            group_id = "repository:" + str(row["repository_id"])
        else:
            group_id = "record:" + str(index)
        groups.setdefault(group_id, []).append(row)
    group_ids = list(groups)
    if len(group_ids) < 2:
        raise SystemExit("Need at least two independent task/repository groups for a leakage-safe validation split.")
    rng = random.Random(args.seed)
    rng.shuffle(group_ids)
    val_group_count = max(1, int(len(group_ids) * args.validation_ratio))
    val_group_ids = set(group_ids[:val_group_count])
    val_rows = [row for key, rows in groups.items() if key in val_group_ids for row in rows]
    train_rows = [row for key, rows in groups.items() if key not in val_group_ids for row in rows]
    if not train_rows or not val_rows:
        raise SystemExit("Training or validation split is empty; add more independent groups.")

    train_jsonl = processed_dir / "train.jsonl"
    val_jsonl = processed_dir / "validation.jsonl"
    write_jsonl(train_jsonl, train_rows)
    write_jsonl(val_jsonl, val_rows)

    # Train tokenizer only on the training split to avoid validation leakage.
    from librecode.tokenizer.train import train_tokenizer
    vocab_size = int(yaml.safe_load(args.model_config.read_text(encoding="utf-8"))["vocab_size"])
    tokenizer_dir = artifact_dir / "tokenizer"
    train_tokenizer(train_jsonl, tokenizer_dir, vocab_size)
    tokenizer_path = tokenizer_dir / "tokenizer.json"

    from librecode.data.tokenize import encode_corpus
    train_tokens = token_dir / "train.u32"
    val_tokens = token_dir / "validation.u32"
    encode_corpus(train_jsonl, tokenizer_path, train_tokens)
    encode_corpus(val_jsonl, tokenizer_path, val_tokens)

    model_values = yaml.safe_load(args.model_config.read_text(encoding="utf-8"))
    train_token_count = train_tokens.stat().st_size // 4
    if train_token_count < args.minimum_training_tokens and not args.allow_small_corpus:
        raise SystemExit(
            f"Only {train_token_count:,} training tokens; at least "
            f"{args.minimum_training_tokens:,} required. Add approved source repositories "
            "or use --allow-small-corpus for an experiment (not a final model)."
        )
    val_token_count = val_tokens.stat().st_size // 4
    effective_seq_len = min(int(model_values["max_seq_len"]), train_token_count - 1)
    if effective_seq_len < 2:
        raise SystemExit("Training corpus is too small for a sequence length of 2.")
    model_values["max_seq_len"] = effective_seq_len
    effective_model_config = processed_dir / "model.effective.yaml"
    effective_model_config.write_text(yaml.safe_dump(model_values, sort_keys=False), encoding="utf-8")

    train_command = [sys.executable, "-m", "librecode.cli", "train",
                     "--tokens", str(train_tokens),
                     "--model-config", str(effective_model_config),
                     "--training-config", str(args.training_config)]
    if args.steps is not None:
        train_command += ["--steps", str(args.steps)]
    if args.device:
        train_command += ["--device", args.device]
    if args.resume:
        train_command += ["--resume", str(args.resume)]
    execute(train_command)

    # Evaluate held-out next-token loss using the trained checkpoint.
    import numpy as np
    import torch
    from librecode.config import ModelConfig
    from librecode.data.dataset import TokenStream
    from librecode.model import LibreCodeLM
    from librecode.training.checkpoint import load_checkpoint

    training_values = yaml.safe_load(args.training_config.read_text(encoding="utf-8"))
    checkpoint_dir = Path(training_values.get("checkpoint_dir", "checkpoints"))
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = ROOT / checkpoint_dir
    checkpoint = checkpoint_dir / "latest.pt"
    model = LibreCodeLM(ModelConfig(**model_values))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    load_checkpoint(checkpoint, model, map_location=device, restore_rng=False)
    model.to(device).eval()
    stream = TokenStream(val_tokens)
    batch_size = 1
    seq_len = min(model.config.max_seq_len, max(2, stream.tokens.size - 1))
    losses = []
    with torch.no_grad():
        for _ in range(min(32, max(1, stream.tokens.size // seq_len))):
            x, y = stream.batch(batch_size, seq_len, device)
            _, loss = model(x, y)
            losses.append(float(loss.item()))
    val_loss = sum(losses) / len(losses)
    metrics = {
        "validation_loss": val_loss,
        "validation_perplexity": float(np.exp(min(val_loss, 80))),
        "validation_batches": len(losses),
    }

    final_dir = artifact_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    torch.save(state["model"], final_dir / "model_state.pt")
    shutil.copy2(tokenizer_path, final_dir / "tokenizer.json")
    shutil.copy2(effective_model_config, final_dir / "model.yaml")
    manifest = {
        "project": "LibreCode-LLM",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "strategy": "hybrid",
        "student_initialization": "random",
        "teacher_families": ["Qwen Coder", "DeepSeek Coder"],
        "training_records": len(train_rows),
        "training_tokens": train_token_count,
        "validation_tokens": val_token_count,
        "validation_records": len(val_rows),
        "accepted_teacher_records": accepted_teacher,
        "unique_records": len(combined),
        "seed": args.seed,
        "device": device,
        "checkpoint_step": int(state["step"]),
        "max_seq_len": effective_seq_len,
        "metrics": metrics,
        "files": ["model_state.pt", "tokenizer.json", "model.yaml"],
    }
    (final_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"final_model": str(final_dir), **manifest}, indent=2), flush=True)


if __name__ == "__main__":
    main()
