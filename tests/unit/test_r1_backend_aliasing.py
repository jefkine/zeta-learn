""" a later in-place change by the caller to a returned output or an input must not change the backward result """
import numpy as np
import pytest

from ztlearn import backend as B


def _rng(seed = 0):
    return np.random.RandomState(seed)


@pytest.mark.parametrize('padding', ['valid', 'same'])
def test_max_pool_backward_unchanged_by_output_write(padding):
    x = _rng().rand(2, 3, 4, 4)
    out, cache = B.max_pool2d_forward(x, (2, 2), (2, 2), padding)
    g   = _rng(1).rand(*out.shape)
    ref = B.max_pool2d_backward(g, cache)
    out *= 0
    assert np.array_equal(ref, B.max_pool2d_backward(g, cache))


@pytest.mark.parametrize('padding', ['valid', 'same'])
def test_max_pool_backward_unchanged_by_input_write(padding):
    x = _rng().rand(2, 3, 4, 4)
    out, cache = B.max_pool2d_forward(x, (2, 2), (2, 2), padding)
    g   = _rng(1).rand(*out.shape)
    ref = B.max_pool2d_backward(g, cache)
    x  *= -1
    assert np.array_equal(ref, B.max_pool2d_backward(g, cache))


@pytest.mark.parametrize('padding', ['valid', 'same'])
def test_avg_pool_backward_unchanged_by_writes(padding):
    x = _rng().rand(2, 3, 4, 4)
    out, cache = B.avg_pool2d_forward(x, (2, 2), (2, 2), padding)
    g   = _rng(1).rand(*out.shape)
    ref = B.avg_pool2d_backward(g, cache)
    out *= 0
    x   *= -1
    assert np.array_equal(ref, B.avg_pool2d_backward(g, cache))


@pytest.mark.parametrize('shape', [(2, 3, 5, 5), (1, 3, 5, 5)])
def test_conv_backward_unchanged_by_writes(shape):
    x = _rng().rand(*shape); w = _rng(1).rand(4, 3, 3, 3); b = _rng(2).rand(4, 1)
    out, cache = B.conv2d_forward(x, w, b, (1, 1), 'same')
    g   = _rng(3).rand(*out.shape)
    ref = B.conv2d_backward(g, cache)
    w  *= 0
    x  *= 0
    out *= 0
    got = B.conv2d_backward(g, cache)
    for r, t in zip(ref, got):
        assert np.array_equal(r, t)


def test_conv_single_filter_backward_unchanged_by_writes():
    x = _rng().rand(2, 3, 5, 5); w = _rng(1).rand(1, 3, 3, 3); b = _rng(2).rand(1, 1)
    out, cache = B.conv2d_forward(x, w, b, (1, 1), 'valid')
    g   = _rng(3).rand(*out.shape)
    ref = B.conv2d_backward(g, cache)
    w  -= 5
    out *= 0
    for r, t in zip(ref, B.conv2d_backward(g, cache)):
        assert np.array_equal(r, t)


def test_embedding_lookup_does_not_alias_weights():
    w   = _rng().rand(5, 3)
    idx = np.array([[1, 2], [2, 4]])
    out = B.embedding_lookup(w, idx)
    w0  = w.copy()
    out *= 0
    assert np.array_equal(w, w0)
    out2 = B.embedding_lookup(w, idx)
    w   *= 0
    assert not np.array_equal(out2, np.zeros_like(out2))
