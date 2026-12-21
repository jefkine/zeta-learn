# -*- coding: utf-8 -*-
"""Unit tests of AddNorm, Sequential(context = ...), Seq2Seq, generate and translate. Expected values are numpy formulas written here or central differences of the loss."""

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.dl.layers import AddNorm, Dense, Embedding, PositionalEncoding, MultiHeadAttention, CrossAttention, FeedForward
from ztlearn.dl.models import Sequential, Seq2Seq, GPT, generate, translate
from ztlearn.differentiation import get_engine
from ztlearn.optimizers import register_opt

S, T, D = 4, 3, 8


def val(x):
    return np.asarray(B.to_numpy(x), dtype = np.float64)


def build(seed = 3):
    B.seed(seed)
    encoder = Sequential(init_method = 'glorot_uniform', layer_prefix = 'e_')
    encoder.add(Embedding(6, D, input_length = S))
    encoder.add(PositionalEncoding())
    encoder.add(AddNorm(MultiHeadAttention(2)))
    encoder.add(AddNorm(FeedForward(16)))
    decoder = Sequential(init_method = 'glorot_uniform', layer_prefix = 'd_', context = encoder)
    decoder.add(Embedding(7, D, input_length = T))
    decoder.add(PositionalEncoding())
    decoder.add(AddNorm(MultiHeadAttention(2, causal = True)))
    decoder.add(AddNorm(CrossAttention(2)))
    decoder.add(AddNorm(FeedForward(16)))
    decoder.add(Dense(7))
    model = Seq2Seq(encoder, decoder)
    model.compile(optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
    return model


def data(n = 3):
    rng = np.random.RandomState(1)
    return np.concatenate([rng.randint(0, 6, (n, S)), rng.randint(0, 7, (n, T))], axis = 1), rng.randint(0, 7, (n, T))


def test_addnorm_forward_is_layernorm_of_x_plus_dense():
    B.seed(1)
    layer = AddNorm(Dense(D))
    layer.name = 'an'
    layer.build((5, D))
    x = np.random.RandomState(0).normal(0, 1, (2, 5, D))
    dense, norm = layer.sublayers()
    w, b = val(dense.weights.value), val(dense.bias.value)
    z = x + x @ w + b
    mu, var = z.mean(-1, keepdims = True), z.var(-1, keepdims = True)
    want = val(norm.gamma.value) * (z - mu) / np.sqrt(var + 1e-5) + val(norm.beta.value)
    assert np.allclose(val(layer.forward(B.asarray(x, dtype = 'float64'), False)), want, atol = 1e-9)
    assert [s.name for s in layer.sublayers()] == ['an/sublayer', 'an/norm']


def test_addnorm_errors():
    with pytest.raises(ValueError, match = 'layer'):
        AddNorm('x')
    with pytest.raises(ValueError, match = 'dropout'):
        AddNorm(Dense(4), dropout = 1.0)
    with pytest.raises(ValueError, match = 'normalization'):
        AddNorm(Dense(4), normalization = 'batch')
    layer = AddNorm(Dense(3))
    with pytest.raises(ValueError):
        layer.build((5, D))


def test_takes_context_flags():
    assert AddNorm(CrossAttention(2)).takes_context is True
    assert AddNorm(Dense(3)).takes_context is False and Dense(3).takes_context is False


def test_context_model_refuses_bad_use():
    with pytest.raises(ValueError, match = 'context'):
        Sequential(context = 3)
    dec = Sequential(context = Sequential())
    dec.add(Embedding(5, D, input_length = T))
    with pytest.raises(ValueError):
        dec.add(CrossAttention(2))
    with pytest.raises(ValueError):
        dec.forward(B.asarray(np.zeros((2, T))), False)


def test_seq2seq_add_and_forward_shapes():
    model = build()
    with pytest.raises(TypeError, match = 'encoder'):
        model.add(Dense(3))
    x, _ = data()
    out = model.forward(B.asarray(x, dtype = 'float64'), False)
    assert tuple(out.shape) == (3, T, 7)
    with pytest.raises(ValueError, match = 'inputs'):
        model.forward(B.asarray(x[:, :S], dtype = 'float64'), False)


def test_gradients_by_central_differences_reach_the_encoder():
    model = build()
    x, y = data()
    engine = get_engine()
    xs, ys = B.asarray(x, dtype = 'float64'), B.asarray(y, dtype = 'int64')

    def loss():
        return float(B.mean(model.objective.forward(model.forward(xs, False), ys)))

    engine.gradients(model, model.objective, xs, ys)
    grads = {p.name: val(p.grad).copy() for p in model.parameters()}
    for name in ('e_embedding_1/weights', 'e_addnorm_1/sublayer/query/weights', 'd_addnorm_2/sublayer/key/weights', 'd_dense_1/bias'):
        p = next(q for q in model.parameters() if q.name == name)
        original = val(p.value).copy()
        for flat in (0, original.size - 1):
            fd = []
            for sign in (1.0, -1.0):
                moved = original.copy().reshape(-1)
                moved[flat] = moved[flat] + sign * 1e-6
                p.value = B.asarray(moved.reshape(original.shape), dtype = 'float64')
                fd.append(loss())
            p.value = B.asarray(original, dtype = 'float64')
            assert abs((fd[0] - fd[1]) / 2e-6 - grads[name].reshape(-1)[flat]) < 1e-6 * max(1.0, abs(grads[name].reshape(-1)[flat])), name
    for p in model.parameters():
        p.grad = None
    engine.release(model)


def test_generate_matches_manual_greedy_and_cache():
    B.seed(2)
    model = Sequential(init_method = 'glorot_uniform')
    model.add(Embedding(7, D, input_length = 6))
    model.add(PositionalEncoding())
    model.add(AddNorm(MultiHeadAttention(2, causal = True)))
    model.add(Dense(7))
    rows = [1, 2]
    for _ in range(9):   # past the window of 6: the window slides
        logits = val(model.forward(B.asarray(np.array([rows[-6:]]), dtype = 'int64'), False))[0, -1]
        rows.append(int(np.argmax(logits)))
    assert generate(model, [1, 2], 9, temperature = 0).tolist() == rows
    assert generate(model, [1, 2], 3, temperature = 0, use_cache = True).tolist() == rows[:5]
    assert generate(model, [1, 2], 0).tolist() == [1, 2]
    assert all(not hasattr(l, 'cached_length') or l.cached_length is None for l in model.all_layers())
    with pytest.raises(ValueError, match = 'model'):
        generate(build(), [1], 2)


def test_translate_matches_manual_greedy_loop():
    model = build()
    src = np.array([[1, 2, 3, 4], [0, 5, 5, 1]])
    memory = model.encode(B.asarray(src, dtype = 'int64'), False)
    tokens = np.full((2, 1), 2)
    for _ in range(T):
        logits = val(model.decode(B.asarray(tokens, dtype = 'int64'), memory, False))[:, -1]
        tokens = np.concatenate([tokens, np.argmax(logits, axis = 1)[:, None]], axis = 1)
    got = translate(model, src, 2)
    assert got.dtype == np.int64 and got.tolist() == tokens[:, 1:].tolist()
    assert translate(model, src[0], 2, max_new_tokens = 0).shape == (0,)
    with pytest.raises(ValueError, match = 'start_token'):
        translate(model, src, 99)
    with pytest.raises(ValueError, match = 'source'):
        translate(model, src + 99, 2)


def test_save_and_load_reproduce_logits(tmp_path):
    a, b = build(1), build(2)
    x, _ = data()
    xs = B.asarray(x, dtype = 'float64')
    path = a.save_weights(str(tmp_path / 'w'))
    b.load_weights(path)
    assert np.allclose(val(a.forward(xs, False)), val(b.forward(xs, False)), atol = 1e-12)
