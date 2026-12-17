# -*- coding: utf-8 -*-

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.dl.layers import Embedding, TiedDense
from ztlearn.dl.models import GPT


def val(x):
    return np.asarray(B.to_numpy(x))


def make(vocab = 6, dim = 3, length = 4):
    emb = Embedding(vocab, dim, input_length = length)
    emb.name = 'embedding_1'
    emb.build((length,))
    rng = np.random.RandomState(0)
    emb.weights.value = B.asarray(rng.uniform(-1, 1, (vocab, dim)), 'float64')
    tied = TiedDense(emb)
    tied.build((length, dim))
    return emb, tied


def test_forward_is_x_times_transposed_weights():
    emb, tied = make()
    x = np.random.RandomState(1).uniform(-1, 1, (2, 4, 3))
    out = val(tied.forward(B.asarray(x, 'float64')))
    assert out.shape == (2, 4, 6)
    np.testing.assert_allclose(out, x @ val(emb.weights.value).T, atol = 1e-12)


def test_backward_hands_gradient_to_embedding_and_adds_it():
    emb, tied = make()
    rng = np.random.RandomState(2)
    x = rng.uniform(-1, 1, (2, 4, 3))
    g = rng.uniform(-1, 1, (2, 4, 6))
    tied.forward(B.asarray(x, 'float64'))
    back = val(tied.backward(B.asarray(g, 'float64')))
    np.testing.assert_allclose(back, g @ val(emb.weights.value), atol = 1e-12)
    expected = g.reshape(-1, 6).T @ x.reshape(-1, 3)
    np.testing.assert_allclose(val(emb.tied_gradient), expected, atol = 1e-12)

    tokens = np.array([[0, 1, 1, 2], [3, 3, 3, 5]])
    emb.forward(tokens)
    assert emb.tied_gradient is None


def test_embedding_adds_tied_gradient_and_clears_it():
    emb, tied = make()
    tokens = np.array([[0, 1, 1, 2]])
    h = emb.forward(tokens)
    g = np.random.RandomState(3).uniform(-1, 1, (1, 4, 6))
    tied.forward(h)
    tied.backward(B.asarray(g, 'float64'))
    tied_part = val(emb.tied_gradient)
    own = np.zeros((6, 3))
    gh = np.random.RandomState(4).uniform(-1, 1, (1, 4, 3))
    for t, tok in enumerate(tokens[0]):
        own[tok] += gh[0, t]
    emb.backward(B.asarray(gh, 'float64'))
    np.testing.assert_allclose(val(emb.weights.grad), own + tied_part, atol = 1e-12)
    assert emb.tied_gradient is None


def test_frozen_source_gets_nothing():
    emb, tied = make()
    emb.trainable = False
    emb.forward(np.array([[0, 1, 2, 3]]))
    tied.forward(B.asarray(np.ones((1, 4, 3)), 'float64'))
    tied.backward(B.asarray(np.ones((1, 4, 6)), 'float64'))
    assert emb.tied_gradient is None


def test_no_parameters():
    _, tied = make()
    assert tied.parameters() == []


def test_errors():
    with pytest.raises(ValueError, match = 'source'):
        TiedDense(object())
    with pytest.raises(ValueError):
        TiedDense(Embedding(5, 3)).build((4, 3))
    emb, _ = make()
    with pytest.raises(ValueError, match = '3') as info:
        TiedDense(emb).build((4, 5))
    assert '5' in str(info.value)


def test_gpt_tie_weights():
    sizes = dict(vocab_size = 7, max_length = 5, embedding_dim = 8, num_layers = 1, num_heads = 2)
    plain = GPT(**sizes)
    tied  = GPT(tie_weights = True, **sizes)
    count = lambda m: sum(int(np.prod(B.shape(p.value))) for p in m.parameters())
    assert count(plain) - count(tied) == 7 * 8 + 7
    assert isinstance(tied.layers[-1], TiedDense) and tied.layers[-1].source is tied.layers[0]
    assert tied.tie_weights is True and plain.tie_weights is False
    for bad in (1, 0, 'yes', None, 1.0, [True]):
        with pytest.raises(ValueError, match = 'tie_weights'):
            GPT(tie_weights = bad, **sizes)
