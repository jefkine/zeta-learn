# -*- coding: utf-8 -*-

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.dl.models import GPT
from ztlearn.dl.layers import MultiHeadAttention, TransformerBlock
from ztlearn.dl.layers.attention.functions import rotary_tables, rotate_pairs, rotate_pairs_back


def reference_rotation(x, base = 10000.0):
    """ x (T, d) rotated pair by pair, written from the formula with plain loops """
    out = np.zeros_like(x)
    for t in range(x.shape[0]):
        for i in range(x.shape[1] // 2):
            angle = t * base ** (-2.0 * i / x.shape[1])
            a, b  = x[t, 2 * i], x[t, 2 * i + 1]
            out[t, 2 * i]     = a * np.cos(angle) - b * np.sin(angle)
            out[t, 2 * i + 1] = a * np.sin(angle) + b * np.cos(angle)
    return out


def test_rotation_matches_the_formula():
    x        = np.random.RandomState(0).randn(2, 3, 5, 6)
    cos, sin = rotary_tables(5, 6, 'float64')
    got      = B.to_numpy(rotate_pairs(B.asarray(x), cos, sin))
    for n in range(2):
        for h in range(3):
            assert np.allclose(got[n, h], reference_rotation(x[n, h]), atol = 1e-12)


def test_inverse_undoes_rotation():
    x        = B.asarray(np.random.RandomState(1).randn(2, 2, 7, 4))
    cos, sin = rotary_tables(7, 4, 'float64')
    back     = B.to_numpy(rotate_pairs_back(rotate_pairs(x, cos, sin), cos, sin))
    assert np.allclose(back, B.to_numpy(x), atol = 1e-12)


def test_position_zero_is_unchanged_and_dtype_follows():
    cos, sin = rotary_tables(3, 4, 'float32')
    assert B.dtype(cos) == 'float32' and B.dtype(sin) == 'float32'
    assert np.allclose(B.to_numpy(cos)[0], 1.0) and np.allclose(B.to_numpy(sin)[0], 0.0)


def test_scores_depend_on_distance_only():
    rng      = np.random.RandomState(2)
    q, k     = rng.randn(4), rng.randn(4)
    cos, sin = rotary_tables(12, 4, 'float64')

    def score(i, j):
        rows_q = np.tile(q, (12, 1))
        rows_k = np.tile(k, (12, 1))
        rq = B.to_numpy(rotate_pairs(B.asarray(rows_q), cos, sin))[i]
        rk = B.to_numpy(rotate_pairs(B.asarray(rows_k), cos, sin))[j]
        return float(rq @ rk)

    assert score(5, 2) == pytest.approx(score(9, 6), abs = 1e-10)
    assert score(3, 3) == pytest.approx(score(11, 11), abs = 1e-10)


def build(rotary, heads = 2, features = 8):
    B.seed(4)
    layer = MultiHeadAttention(heads, causal = True, rotary = rotary)
    layer.build((5, features))
    return layer


def test_rotary_changes_output_but_not_parameters():
    x = B.asarray(np.random.RandomState(3).randn(2, 5, 8))
    plain, rotated = build(False), build(True)
    assert [p.name for p in plain.parameters()] == [p.name for p in rotated.parameters()]
    for a, b in zip(plain.parameters(), rotated.parameters()):
        b.value = B.copy(a.value)
    assert rotated.rotary is True and plain.rotary is False
    assert not np.allclose(B.to_numpy(plain.forward(x)), B.to_numpy(rotated.forward(x)))


def test_backward_matches_finite_differences():
    layer = build(True)
    x     = np.random.RandomState(5).randn(1, 4, 8)
    w     = np.random.RandomState(6).randn(1, 4, 8)

    def loss(values):
        return float(np.sum(B.to_numpy(layer.forward(B.asarray(values))) * w))

    layer.forward(B.asarray(x))
    got  = B.to_numpy(layer.backward(B.asarray(w)))
    want = np.zeros_like(x)
    for index in np.ndindex(*x.shape):
        up, down = x.copy(), x.copy()
        up[index] += 1e-6
        down[index] -= 1e-6
        want[index] = (loss(up) - loss(down)) / 2e-6
    assert np.max(np.abs(got - want)) < 1e-6 * max(1.0, np.max(np.abs(want))) * 10


@pytest.mark.parametrize('cls, kwargs', [(MultiHeadAttention, {'num_heads': 2}), (TransformerBlock, {'num_heads': 2})])
@pytest.mark.parametrize('bad', [1, 'yes', None])
def test_rotary_must_be_a_bool(cls, kwargs, bad):
    with pytest.raises(ValueError, match = 'rotary'):
        cls(rotary = bad, **kwargs)


def test_odd_head_size_is_refused_at_build():
    with pytest.raises(ValueError, match = '3'):
        MultiHeadAttention(2, rotary = True).build((4, 6))


def test_block_passes_rotary_to_attention():
    block = TransformerBlock(2, causal = True, rotary = True)
    block.build((4, 8))
    assert block.rotary is True and block.attention_layer.rotary is True


def test_gpt_rotary_structure():
    B.seed(1)
    rot = GPT(10, 8, 16, 2, 4, positional = 'rotary')
    lrn = GPT(10, 8, 16, 2, 4, positional = 'learned')
    names = [type(layer).__name__ for layer in rot.layers]
    assert names == ['Embedding', 'TransformerBlock', 'TransformerBlock', 'LayerNormalization', 'Dense']
    assert all(layer.attention_layer.rotary for layer in rot.layers if isinstance(layer, TransformerBlock))
    assert not any(layer.attention_layer.rotary for layer in lrn.layers if isinstance(layer, TransformerBlock))
    count = lambda m: sum(B.size(p.value) for p in m.parameters())
    assert count(lrn) - count(rot) == 8 * 16
    out = rot.forward(B.asarray(np.array([[1, 2, 3]])), training = False)
    assert B.shape(out) == (1, 3, 10)


def test_gpt_errors():
    with pytest.raises(ValueError, match = 'positional'):
        GPT(10, 8, 16, 2, 4, positional = 'alibi')
    with pytest.raises(ValueError, match = '3'):
        GPT(10, 8, 12, 2, 4, positional = 'rotary')
