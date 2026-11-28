import numpy as np
import pytest

from librecode.data.dataset import TokenStream


def test_token_stream_returns_shifted_batches(tmp_path):
    path = tmp_path / "tokens.bin"
    np.arange(20, dtype="<u4").tofile(path)
    stream = TokenStream(path)
    x, y = stream.batch(3, 4, "cpu")
    assert x.shape == (3, 4)
    assert y.shape == (3, 4)
    assert (y - x).eq(1).all()


def test_token_stream_rejects_misaligned_file(tmp_path):
    path = tmp_path / "bad.bin"
    path.write_bytes(b"abc")
    with pytest.raises(ValueError):
        TokenStream(path)
