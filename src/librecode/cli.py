"""Command-line interface for corpus preparation and model training."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
import yaml

from librecode.config import ModelConfig
from librecode.model import LibreCodeLM


def _load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle) or {}
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(prog="librecode")
    sub = parser.add_subparsers(dest="command", required=True)

    scan = sub.add_parser("scan", help="scan a local source repository into JSONL")
    scan.add_argument("root", type=Path)
    scan.add_argument("output", type=Path)
    scan.add_argument("--repository-id", required=True)
    scan.add_argument("--repository-url", required=True)
    scan.add_argument("--revision", required=True)
    scan.add_argument("--license-id", required=True)
    scan.add_argument("--extensions", default=".c,.h,.cpp,.hpp,.rs,.go,.py,.sh,.toml,.yaml,.yml")
    scan.add_argument("--max-file-bytes", type=int, default=1_048_576)

    tok = sub.add_parser("tokenize", help="encode scanned JSONL records to a uint32 token stream")
    tok.add_argument("corpus", type=Path)
    tok.add_argument("tokenizer", type=Path)
    tok.add_argument("output", type=Path)

    train = sub.add_parser("train", help="train or resume the language model")
    train.add_argument("--tokens", type=Path, required=True)
    train.add_argument("--model-config", type=Path, default=Path("configs/model.yaml"))
    train.add_argument("--training-config", type=Path, default=Path("configs/training.yaml"))
    train.add_argument("--steps", type=int, default=None, help="additional optimizer steps")
    train.add_argument("--resume", type=Path, default=None)
    train.add_argument("--device", default=None, help="for example cpu or cuda")

    args = parser.parse_args()
    if args.command == "scan":
        from librecode.data.scan import scan_repository
        extensions = {item.strip().lower() for item in args.extensions.split(",")}
        count = scan_repository(
            args.root, args.output, extensions,
            repository_id=args.repository_id, repository_url=args.repository_url,
            revision=args.revision, license_id=args.license_id,
            max_file_bytes=args.max_file_bytes,
        )
        print(f"Collected {count} source files into {args.output}")
    elif args.command == "tokenize":
        from librecode.data.tokenize import encode_corpus
        count = encode_corpus(args.corpus, args.tokenizer, args.output)
        print(f"Wrote {count:,} tokens to {args.output}")
    elif args.command == "train":
        from librecode.data.dataset import TokenStream
        from librecode.training.loop import train as run_training
        model_values = _load_yaml(args.model_config)
        training_values = _load_yaml(args.training_config)
        seed = int(training_values.pop("seed", 1337))
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        model = LibreCodeLM(ModelConfig(**model_values))
        steps = args.steps if args.steps is not None else int(training_values.pop("max_steps", 10000))
        training_values.pop("max_steps", None)
        training_values.pop("warmup_steps", None)
        training_values.pop("gradient_accumulation_steps", None)
        training_values.pop("checkpoint_dir", None)
        run_training(
            model, TokenStream(args.tokens), steps=steps,
            accumulation=int(_load_yaml(args.training_config).get("gradient_accumulation_steps", 1)),
            checkpoint_dir=Path(_load_yaml(args.training_config).get("checkpoint_dir", "checkpoints")),
            resume=args.resume, device=args.device, **training_values,
        )


if __name__ == "__main__":
    main()
