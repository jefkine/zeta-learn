import numpy as np
import pytest

torch = pytest.importorskip('torch')

from ztlearn import backend as B
from ztlearn.dl.models import GPT
from ztlearn.utils import CharTokenizer, next_token_pairs


@pytest.fixture(autouse = True)
def torch_backend():
    previous = (B.get_backend(), B.floatx(), B.get_differentiation())
    B.set_backend('torch')
    B.set_floatx('float64')
    yield
    B.set_backend(previous[0])
    B.set_floatx(previous[1])
    B.set_differentiation(previous[2])


@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_generate_on_torch_returns_numpy_and_leaves_no_graph(mode):
    B.set_differentiation(mode)
    B.seed(4)
    model = GPT(7, 6, 8, 2, 2)
    out   = model.generate(B.asarray([[1, 2, 3]], dtype = 'int64'), 8, temperature = 1.0, top_k = 3)
    assert type(out) is np.ndarray and out.dtype == np.int64 and out.shape == (1, 11)
    assert all(not p.value.requires_grad and p.grad is None for p in model.parameters())


def test_fit_on_next_token_pairs_and_decode_a_backend_array():
    B.seed(1)
    tok  = CharTokenizer('abcabcabcabcabcabcabc')
    x, y = next_token_pairs(tok.encode('abcabcabcabcabcabcabc'), 6)
    model = GPT(tok.vocab_size, 6, 8, 1, 2)
    model.compile(optimizer = 'adam')
    stats = model.fit(x, y, batch_size = 4, epochs = 2)
    assert np.isfinite(stats['train_loss'][-1])
    assert tok.decode(B.asarray([0, 1, 2], dtype = 'int64')) == 'abc'
