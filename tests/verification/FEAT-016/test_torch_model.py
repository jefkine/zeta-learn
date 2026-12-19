"""Verifier: whole padded model on numpy vs torch, manual and auto, and translate with end_token on torch."""
import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.dl.models import Transformer
from ztlearn.optimizers import register_opt
from ztlearn.utils import seq2seq_pairs

torch = pytest.importorskip('torch')
PAD, START = 0, 2


def make_data():
    rs = np.random.RandomState(4)
    src = rs.randint(3, 8, (6, 5))
    for i, l in enumerate(rs.randint(1, 6, 6)):
        src[i, l:] = PAD
    tgt = rs.randint(3, 8, (6, 4))
    for i, l in enumerate(rs.randint(1, 5, 6)):
        tgt[i, l:] = PAD
    return src, tgt


def run(backend, mode):
    B.set_backend('numpy')
    B.set_differentiation('manual')
    B.set_backend(backend)
    B.set_floatx('float64')
    B.set_differentiation(mode)
    src, tgt = make_data()
    x, y = seq2seq_pairs(src, tgt, START, pad_token = PAD)
    B.seed(1)
    model = Transformer(8, 8, 5, 4, 16, 2, 2, positional = 'sinusoidal', pad_token = PAD)
    # same weights on both backends: draw on numpy then load
    B.set_backend('numpy'); B.set_differentiation('manual'); B.set_floatx('float64'); B.seed(1)
    ref = Transformer(8, 8, 5, 4, 16, 2, 2, positional = 'sinusoidal', pad_token = PAD)
    weights = {p.name: np.array(B.to_numpy(p.value)) for p in ref.parameters()}
    B.set_backend(backend); B.set_floatx('float64'); B.set_differentiation(mode)
    model = Transformer(8, 8, 5, 4, 16, 2, 2, positional = 'sinusoidal', pad_token = PAD)
    for p in model.parameters():
        p.value = B.asarray(weights[p.name])
    model.compile(optimizer = register_opt(optimizer_name = 'sgd', lr = 0.1))
    loss = model.train_on_batch(x, y)
    new = {p.name: np.array(B.to_numpy(p.value)) for p in model.parameters()}
    toks = model.translate(src, START, max_new_tokens = 4, end_token = 5)
    return loss, new, toks


@pytest.fixture(autouse = True)
def restore():
    yield
    B.set_backend('numpy'); B.set_differentiation('manual'); B.set_floatx('float32')


def test_all_four_combinations_agree():
    base = run('numpy', 'manual')
    for backend, mode in (('numpy', 'auto'), ('torch', 'manual'), ('torch', 'auto')):
        loss, new, toks = run(backend, mode)
        assert float(loss[0] if isinstance(loss, (tuple, list)) else loss) == pytest.approx(float(base[0][0] if isinstance(base[0], (tuple, list)) else base[0]), rel = 1e-8)
        for k in new:
            assert np.allclose(new[k], base[1][k], atol = 1e-9, rtol = 1e-7), (backend, mode, k)
        assert toks.dtype == np.int64 and np.array_equal(toks, base[2]), (backend, mode)
