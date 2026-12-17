# -*- coding: utf-8 -*-

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.dl.models import GPT, Sequential
from ztlearn.dl.layers import MultiHeadAttention, PositionalEmbedding, PositionalEncoding

CUTS = [[7], [1] * 7, [2, 3, 2], [1, 6], [3, 1, 3]]


def attention(causal = True, rotary = False, seed = 3):
    B.seed(seed)
    layer = MultiHeadAttention(2, causal = causal, rotary = rotary)
    layer.init_method = 'glorot_uniform'
    layer.build((7, 8))
    return layer


def data(batch = 2, length = 7, features = 8, seed = 0):
    return B.asarray(np.random.RandomState(seed).randn(batch, length, features))


def pieces(x, cut):
    start = 0
    for size in cut:
        yield x[:, start:start + size, :]
        start = start + size


@pytest.mark.parametrize('rotary', [False, True])
@pytest.mark.parametrize('cut', CUTS)
def test_incremental_attention_equals_the_full_pass(rotary, cut):
    layer = attention(rotary = rotary)
    x     = data()
    full  = B.to_numpy(layer.forward(x))
    full_weights = B.to_numpy(layer.attention_weights)

    layer.start_cache()
    assert layer.cached_length == 0
    seen, rows = 0, []
    for piece in pieces(x, cut):
        rows.append(B.to_numpy(layer.forward(piece)))
        seen = seen + piece.shape[1]
        assert layer.cached_length == seen
        weights = B.to_numpy(layer.attention_weights)
        assert weights.shape == (2, 2, piece.shape[1], seen)
        assert np.allclose(weights, full_weights[:, :, seen - piece.shape[1]:seen, :seen], atol = 1e-10)

    assert np.allclose(np.concatenate(rows, axis = 1), full, atol = 1e-10)


def test_stop_cache_restores_the_full_pass():
    layer = attention()
    x     = data()
    full  = B.to_numpy(layer.forward(x))

    layer.start_cache()
    layer.forward(x[:, :3, :])
    layer.stop_cache()
    layer.stop_cache()
    assert layer.cached_length is None
    assert np.array_equal(B.to_numpy(layer.forward(x)), full)


def test_start_cache_twice_drops_the_cache():
    layer = attention()
    x     = data()
    layer.start_cache()
    layer.forward(x[:, :3, :])
    layer.start_cache()
    assert layer.cached_length == 0
    first = B.to_numpy(layer.forward(x[:, :1, :]))
    layer.stop_cache()
    assert np.allclose(first, B.to_numpy(layer.forward(x[:, :1, :])), atol = 1e-12)


def test_non_causal_incremental_attends_to_everything_seen():
    layer = attention(causal = False)
    x     = data()
    layer.start_cache()
    layer.forward(x[:, :4, :])
    got = B.to_numpy(layer.forward(x[:, 4:6, :]))
    layer.stop_cache()
    prefix = B.to_numpy(layer.forward(x[:, :6, :]))
    # a full pass over the first 6 positions is also non-causal: its rows 4 and 5 see positions 0..5, as the incremental pass does
    assert np.allclose(got, prefix[:, 4:6, :], atol = 1e-10)


def test_the_cache_holds_no_traced_value_and_is_not_a_parameter():
    layer = attention()
    names = [p.name for p in layer.parameters()]
    layer.start_cache()
    layer.forward(data())
    assert [p.name for p in layer.parameters()] == names
    assert layer.buffers() == {}
    assert tuple(layer.cached_key.shape) == (2, 2, 7, 4)


def test_batch_size_change_raises_and_keeps_the_cache():
    layer = attention()
    layer.start_cache()
    layer.forward(data(batch = 2)[:, :3, :])
    with pytest.raises(ValueError) as error:
        layer.forward(data(batch = 3)[:, :1, :])
    assert '2' in str(error.value) and '3' in str(error.value)
    assert layer.cached_length == 3
    assert tuple(layer.cached_key.shape) == (2, 2, 3, 4)


@pytest.mark.parametrize('make', [attention, lambda: positional('embedding'), lambda: positional('encoding')])
def test_backward_in_incremental_mode_raises_runtime_error(make):
    layer = make()
    layer.start_cache()
    layer.forward(data()[:, :2, :])
    with pytest.raises(RuntimeError, match = 'cache'):
        layer.backward(data()[:, :2, :])


def positional(kind, max_length = 7):
    B.seed(4)
    layer = PositionalEmbedding(max_length) if kind == 'embedding' else PositionalEncoding()
    layer.init_method = 'glorot_uniform'
    layer.build((7, 8))
    return layer


@pytest.mark.parametrize('kind', ['embedding', 'encoding'])
@pytest.mark.parametrize('cut', CUTS)
def test_incremental_positions_equal_the_full_pass(kind, cut):
    layer = positional(kind)
    x     = data()
    full  = B.to_numpy(layer.forward(x))
    layer.start_cache()
    rows = [B.to_numpy(layer.forward(piece)) for piece in pieces(x, cut)]
    assert layer.cached_length == 7
    assert np.allclose(np.concatenate(rows, axis = 1), full, atol = 1e-12)


def test_learned_positions_raise_beyond_max_length_and_keep_the_count():
    layer = positional('embedding')
    layer.start_cache()
    layer.forward(data())
    with pytest.raises(ValueError, match = 'max_length'):
        layer.forward(data()[:, :1, :])
    assert layer.cached_length == 7


def test_building_again_turns_the_mode_off():
    layer = attention()
    layer.start_cache()
    layer.build((7, 8))
    assert layer.cached_length is None


def gpt(positional = 'learned', dtype = 'float64', **kwargs):
    B.seed(2)
    return GPT(7, 6, 8, 2, 2, positional = positional, **kwargs)


@pytest.mark.parametrize('positional', ['learned', 'sinusoidal', 'rotary'])
@pytest.mark.parametrize('prompt, new', [([1], 9), ([1, 2, 3], 5), ([1, 2, 3, 4, 5, 6], 5), ([1, 2, 3, 4, 5, 6, 0, 1], 3)])
@pytest.mark.parametrize('temperature, top_k', [(0, None), (0.8, 3)])
def test_generate_with_the_cache_gives_the_same_tokens(positional, prompt, new, temperature, top_k):
    model = gpt(positional)
    B.seed(9)
    plain = model.generate(prompt, new, temperature = temperature, top_k = top_k, use_cache = False)
    B.seed(9)
    cached = model.generate(prompt, new, temperature = temperature, top_k = top_k, use_cache = True)
    assert np.array_equal(plain, cached)
    assert all(layer.cached_length is None for layer in model.all_layers() if hasattr(layer, 'start_cache'))


def test_generate_feeds_the_prompt_once_then_one_token():
    model = gpt()
    sizes = []
    real  = model.forward

    def spy(x, training = False):
        sizes.append(tuple(x.shape))
        return real(x, training = training)

    model.forward = spy
    model.generate([1, 2, 3], 5, temperature = 0, use_cache = True)
    # the sequence reaches max_length = 6 at the fourth step; the fifth slides, so it is uncached
    assert sizes == [(1, 3), (1, 1), (1, 1), (1, 1), (1, 6)]


def test_non_bool_use_cache_is_refused_first():
    model = gpt()
    for bad in [1, 'yes', None]:
        with pytest.raises(ValueError, match = 'use_cache'):
            model.generate([1, 2], 2, use_cache = bad)


def test_every_layer_is_stopped_when_a_step_raises():
    model = gpt()
    calls = []
    real  = model.forward

    def failing(x, training = False):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError('boom')
        return real(x, training = training)

    model.forward = failing
    with pytest.raises(RuntimeError, match = 'boom'):
        model.generate([1, 2], 4, temperature = 0, use_cache = True)
    assert all(layer.cached_length is None for layer in model.all_layers() if hasattr(layer, 'start_cache'))
