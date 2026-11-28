#!/usr/bin/env python3
"""Run autoregressive code generation with an exported LibreCode-LLM model."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from tokenizers import Tokenizer

from librecode.config import ModelConfig
from librecode.model import LibreCodeLM


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/final"))
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.temperature < 0 or args.top_k < 1:
        parser.error("max-new-tokens and top-k must be positive; temperature cannot be negative")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    config_values = yaml.safe_load((args.model_dir / "model.yaml").read_text(encoding="utf-8"))
    model = LibreCodeLM(ModelConfig(**config_values))
    state = torch.load(args.model_dir / "model_state.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()

    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    encoded = tokenizer.encode(args.prompt).ids
    if not encoded:
        parser.error("Prompt produced no tokens")
    input_ids = torch.tensor([encoded[-model.config.max_seq_len:]], dtype=torch.long, device=device)
    generated = []
    eos_id = tokenizer.token_to_id("</s>")

    with torch.inference_mode():
        for _ in range(args.max_new_tokens):
            context = input_ids[:, -model.config.max_seq_len:]
            logits, _ = model(context)
            next_logits = logits[:, -1, :]
            if args.temperature == 0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                next_logits = next_logits / args.temperature
                if args.top_k < next_logits.size(-1):
                    values, _ = torch.topk(next_logits, args.top_k)
                    cutoff = values[:, -1].unsqueeze(-1)
                    next_logits = next_logits.masked_fill(next_logits < cutoff, float("-inf"))
                probabilities = torch.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)
            token_id = int(next_token.item())
            if eos_id is not None and token_id == eos_id:
                break
            generated.append(token_id)
            input_ids = torch.cat((input_ids, next_token), dim=1)

    print(tokenizer.decode(generated))


if __name__ == "__main__":
    main()
