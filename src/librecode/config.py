from dataclasses import dataclass


@dataclass(slots=True)
class ModelConfig:
    vocab_size: int = 8192
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    max_seq_len: int = 1024
    multiple_of: int = 128
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.vocab_size < 2 or self.n_layers < 1 or self.max_seq_len < 2:
            raise ValueError("vocab_size, n_layers and max_seq_len are too small")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
