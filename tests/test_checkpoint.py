import torch

from librecode.config import ModelConfig
from librecode.model import LibreCodeLM
from librecode.training.checkpoint import load_checkpoint, save_checkpoint


def test_checkpoint_restores_model_and_optimizer(tmp_path):
    config = ModelConfig(vocab_size=32, d_model=32, n_layers=1, n_heads=4,
                         max_seq_len=8, multiple_of=16)
    model = LibreCodeLM(config)
    optimizer = torch.optim.AdamW(model.parameters())
    path = tmp_path / "latest.pt"
    save_checkpoint(path, model, optimizer, 17, {"test": True})
    expected = {key: value.clone() for key, value in model.state_dict().items()}
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(1)
    step = load_checkpoint(path, model, optimizer)
    assert step == 17
    for key, value in model.state_dict().items():
        assert torch.equal(value, expected[key])
