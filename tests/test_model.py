import torch

from librecode.config import ModelConfig
from librecode.model import LibreCodeLM


def test_forward_and_backward():
    cfg = ModelConfig(vocab_size=128, d_model=64, n_layers=2, n_heads=4,
                      max_seq_len=32, multiple_of=32)
    model = LibreCodeLM(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (2, 16))
    targets = torch.randint(0, cfg.vocab_size, (2, 16))
    logits, loss = model(tokens, targets)
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    assert model.embedding.weight.grad is not None


def test_rejects_long_sequence():
    cfg = ModelConfig(vocab_size=64, d_model=32, n_layers=1, n_heads=4,
                      max_seq_len=8, multiple_of=16)
    model = LibreCodeLM(cfg)
    try:
        model(torch.ones((1, 9), dtype=torch.long))
    except ValueError:
        return
    raise AssertionError("expected sequence length validation")
