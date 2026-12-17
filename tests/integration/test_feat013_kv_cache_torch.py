import numpy as np
import pytest

torch = pytest.importorskip('torch')

from ztlearn import backend as B
from ztlearn.dl.models import GPT
from ztlearn.dl.layers import MultiHeadAttention, PositionalEmbedding, PositionalEncoding


@pytest.fixture(autouse = True)
def torch_backend():
    previous = (B.get_backend(), B.floatx(), B.get_differentiation())
    B.set_backend('torch')
    B.set_floatx('float64')
    yield
    B.set_backend(previous[0])
    B.set_floatx(previous[1])
    B.set_differentiation(previous[2])


def started(model):
    return [layer for layer in model.all_layers() if hasattr(layer, 'start_cache')]


@pytest.mark.parametrize('rotary', [False, True])
def test_incremental_attention_equals_the_full_pass_on_torch(rotary):
    B.seed(3)
    layer = MultiHeadAttention(2, causal = True, rotary = rotary)
    layer.init_method = 'glorot_uniform'
    layer.build((7, 8))
    x    = B.asarray(np.random.RandomState(0).randn(2, 7, 8))
    full = B.to_numpy(layer.forward(x))

    layer.start_cache()
    rows = [B.to_numpy(layer.forward(x[:, a:b, :])) for a, b in [(0, 2), (2, 3), (3, 7)]]
    assert layer.cached_length == 7
    assert np.allclose(np.concatenate(rows, axis = 1), full, atol = 1e-10)
    assert not layer.cached_key.requires_grad


@pytest.mark.parametrize('cls', [PositionalEmbedding, PositionalEncoding])
def test_incremental_positions_equal_the_full_pass_on_torch(cls):
    B.seed(4)
    layer = cls(7) if cls is PositionalEmbedding else cls()
    layer.init_method = 'glorot_uniform'
    layer.build((7, 8))
    x    = B.asarray(np.random.RandomState(1).randn(2, 7, 8))
    full = B.to_numpy(layer.forward(x))
    layer.start_cache()
    rows = [B.to_numpy(layer.forward(x[:, a:b, :])) for a, b in [(0, 1), (1, 5), (5, 7)]]
    assert np.allclose(np.concatenate(rows, axis = 1), full, atol = 1e-12)


@pytest.mark.parametrize('mode', ['manual', 'auto'])
@pytest.mark.parametrize('positional', ['learned', 'sinusoidal', 'rotary'])
@pytest.mark.parametrize('prompt, new', [([1, 2, 3], 5), ([1, 2, 3, 4, 5, 6, 0, 1], 3)])
def test_generate_with_the_cache_gives_the_same_tokens_on_torch(mode, positional, prompt, new):
    B.set_differentiation(mode)
    B.seed(2)
    model = GPT(7, 6, 8, 2, 2, positional = positional)
    B.seed(9)
    plain = model.generate(prompt, new, temperature = 0.9, top_k = 4, use_cache = False)
    B.seed(9)
    cached = model.generate(prompt, new, temperature = 0.9, top_k = 4, use_cache = True)
    assert np.array_equal(plain, cached)
    assert all(layer.cached_length is None for layer in started(model))
    assert all(p.grad is None for p in model.parameters())
