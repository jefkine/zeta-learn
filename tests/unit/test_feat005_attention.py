# -*- coding: utf-8 -*-
"""Unit tests of Dense on N-D input, Attention and MultiHeadAttention. Inputs go through the backend and results are read
with B.to_numpy, so the tests do not depend on the active backend. Expected values come from plain Python loops and from
central differences, not from the library."""

import math

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.dl.layers import Dense, Attention, MultiHeadAttention
from gradcheck import numerical_gradient, numerical_parameter_gradient, assert_gradients_close


def val(x):
    return np.asarray(B.to_numpy(x))


def build(layer, shape, name = 'layer_1'):
    layer.name = name
    layer.build(shape)
    return layer


def randomise(layer, seed):
    rng = np.random.RandomState(seed)
    for p in layer.parameters():
        p.value = B.asarray(rng.uniform(-1, 1, tuple(B.shape(p.value))), B.dtype(p.value))


def weights_of(layer, short):
    sub = [s for s in layer.sublayers() if s.name.endswith('/' + short)][0]
    return val(sub.weights.value), val(sub.bias.value)[0]


def reference_head(q, k, v, causal):
    """ plain loops: q, k, v are lists of rows (T x d); returns (output rows, weight rows) """
    length, size = len(q), len(q[0])
    out, att = [], []
    for i in range(length):
        allowed = [j for j in range(length) if (j <= i or not causal)]
        scores  = {j: math.fsum(q[i][f] * k[j][f] for f in range(size)) / math.sqrt(size) for j in allowed}
        top     = max(scores.values())
        exps    = {j: math.exp(scores[j] - top) for j in allowed}
        total   = math.fsum(exps.values())
        row     = [exps[j] / total if j in exps else 0.0 for j in range(length)]
        att.append(row)
        out.append([math.fsum(row[j] * v[j][f] for j in range(length)) for f in range(size)])
    return out, att


def project(x, w, b):
    return [[math.fsum(row[a] * w[a][c] for a in range(len(row))) + b[c] for c in range(w.shape[1])] for row in x]


def reference_attention(layer, x, heads, causal, with_output):
    wq, bq = weights_of(layer, 'query')
    wk, bk = weights_of(layer, 'key')
    wv, bv = weights_of(layer, 'value')
    outs, atts = [], []
    for sample in x:
        q, k, v   = project(sample, wq, bq), project(sample, wk, bk), project(sample, wv, bv)
        size      = len(q[0]) // heads
        head_out, head_att = [], []
        for h in range(heads):
            sl = slice(h * size, (h + 1) * size)
            o, a = reference_head([r[sl] for r in q], [r[sl] for r in k], [r[sl] for r in v], causal)
            head_out.append(o); head_att.append(a)
        joined = [[value for h in range(heads) for value in head_out[h][t]] for t in range(len(q))]
        if with_output:
            wo, bo = weights_of(layer, 'output')
            joined = project(joined, wo, bo)
        outs.append(joined); atts.append(head_att)
    return np.array(outs), np.array(atts)


def make(kind, causal, units = None, heads = 2, shape = (5, 4), seed = 3):
    layer = Attention(units, causal) if kind == 'attn' else MultiHeadAttention(heads, causal)
    build(layer, shape)
    randomise(layer, seed)
    return layer


# ------------------------------------------------------------------ Dense

def test_dense_structure_for_input_shapes_of_length_1_2_3():
    one = build(Dense(5), (3,))
    assert tuple(val(one.weights.value).shape) == (3, 5) and one.output_shape == (5,)
    two = build(Dense(5), (7, 3))
    assert tuple(val(two.weights.value).shape) == (3, 5) and tuple(val(two.bias.value).shape) == (1, 5)
    assert two.output_shape == (7, 5)
    assert build(Dense(5), (2, 7, 3)).output_shape == (2, 7, 5)


@pytest.mark.parametrize('sample_shape', [(4, 3), (2, 4, 3)])
def test_dense_forward_and_backward_on_higher_ranks(sample_shape):
    layer = build(Dense(5), sample_shape)
    randomise(layer, 1)
    rng   = np.random.RandomState(2)
    x     = rng.randn(*((2,) + sample_shape))
    g     = rng.randn(*((2,) + sample_shape[:-1] + (5,)))
    w, b  = val(layer.weights.value), val(layer.bias.value)
    y     = val(layer.forward(B.asarray(x)))
    assert np.allclose(y, x @ w + b, atol = 1e-12)

    back  = val(layer.backward(B.asarray(g)))
    rows  = x.reshape(-1, 3)
    grows = g.reshape(-1, 5)
    assert np.allclose(back, g @ w.T, atol = 1e-12)
    assert np.allclose(val(layer.weights.grad), rows.T @ grows, atol = 1e-10)
    assert np.allclose(val(layer.bias.grad), grows.sum(axis = 0, keepdims = True), atol = 1e-10)


def test_dense_two_dimensional_backward_is_the_closed_form():
    layer = build(Dense(2), (3,))
    randomise(layer, 4)
    rng   = np.random.RandomState(5)
    x, g  = rng.randn(4, 3), rng.randn(4, 2)
    layer.forward(B.asarray(x))
    back  = val(layer.backward(B.asarray(g)))
    assert np.allclose(back, g @ val(layer.weights.value).T, atol = 1e-12)
    assert np.allclose(val(layer.weights.grad), x.T @ g, atol = 1e-12)
    assert np.allclose(val(layer.bias.grad), g.sum(axis = 0, keepdims = True), atol = 1e-12)


def test_dense_frozen_on_three_dimensions_sets_no_gradient():
    layer = build(Dense(2), (3, 4))
    layer.trainable = False
    layer.forward(B.asarray(np.ones((2, 3, 4))))
    back = layer.backward(B.asarray(np.ones((2, 3, 2))))
    assert tuple(B.shape(back)) == (2, 3, 4)
    assert layer.weights.grad is None


# ------------------------------------------------------------------ structure and errors

def test_attention_sublayers_shapes_and_output_shape():
    layer = build(Attention(), (6, 8), 'att')
    assert sorted(s.name for s in layer.sublayers()) == ['att/key', 'att/query', 'att/value']
    assert layer.output_shape == (6, 8) and layer.attention_weights is None
    smaller = build(Attention(units = 4), (6, 8))
    assert smaller.output_shape == (6, 4) and tuple(val(smaller.sublayers()[0].weights.value).shape) == (8, 4)
    multi = build(MultiHeadAttention(2), (6, 8))
    assert len(multi.parameters()) == 8 and multi.output_shape == (6, 8)


@pytest.mark.parametrize('units', [0, -3, 1.5, True, False, '8', [4]])
def test_attention_rejects_a_bad_units(units):
    with pytest.raises(ValueError, match = 'units'):
        Attention(units)


@pytest.mark.parametrize('heads', [0, -2, 1.5, '2', None, [2], True])
def test_multihead_rejects_a_bad_num_heads(heads):
    with pytest.raises(ValueError, match = 'num_heads'):
        MultiHeadAttention(heads)


@pytest.mark.parametrize('cls, args', [(Attention, ()), (MultiHeadAttention, (2,))])
@pytest.mark.parametrize('causal', [1, 0, 1.0, None, 'yes'])
def test_attention_rejects_a_causal_that_is_not_a_bool(cls, args, causal):
    with pytest.raises(ValueError, match = 'causal'):
        cls(*args, causal = causal)


def test_build_errors():
    with pytest.raises(ValueError, match = 'num_heads'):
        build(MultiHeadAttention(3), (6, 8))
    for shape in [(), (8,), (2, 6, 8), (1, 2, 6, 8)]:
        for layer in (Attention(), MultiHeadAttention(2)):
            with pytest.raises(ValueError, match = 'input_shape'):
                build(layer, shape)


# ------------------------------------------------------------------ forward values

@pytest.mark.parametrize('causal', [False, True])
@pytest.mark.parametrize('units', [None, 3, 6])
def test_attention_forward_matches_the_loop_reference(causal, units):
    layer = make('attn', causal, units = units)
    x     = np.random.RandomState(9).randn(2, 5, 4)
    y     = val(layer.forward(B.asarray(x)))
    ref_y, ref_a = reference_attention(layer, x, 1, causal, False)
    assert np.allclose(y, ref_y, atol = 1e-10)
    assert np.allclose(val(layer.attention_weights), ref_a[:, 0], atol = 1e-10)


@pytest.mark.parametrize('causal', [False, True])
@pytest.mark.parametrize('heads', [1, 2, 4])
def test_multihead_forward_matches_the_loop_reference(causal, heads):
    layer = make('mha', causal, heads = heads)
    x     = np.random.RandomState(9).randn(2, 5, 4)
    y     = val(layer.forward(B.asarray(x)))
    ref_y, ref_a = reference_attention(layer, x, heads, causal, True)
    assert np.allclose(y, ref_y, atol = 1e-10)
    assert val(layer.attention_weights).shape == (2, heads, 5, 5)
    assert np.allclose(val(layer.attention_weights), ref_a, atol = 1e-10)


def test_causal_weights_are_exactly_zero_above_the_diagonal_and_rows_sum_to_one():
    layer = make('attn', True)
    layer.forward(B.asarray(np.random.RandomState(1).randn(3, 5, 4) * 1000))
    a = val(layer.attention_weights)
    assert np.all(a[:, np.triu_indices(5, 1)[0], np.triu_indices(5, 1)[1]] == 0.0)
    assert np.allclose(a.sum(axis = -1), 1.0, atol = 1e-12)


def test_zero_query_and_key_give_equal_weights():
    layer = build(Attention(causal = True), (4, 3))
    randomise(layer, 2)
    for sub in layer.sublayers():
        if sub.name.endswith(('query', 'key')):
            sub.weights.value = B.zeros_like(sub.weights.value)
            sub.bias.value   = B.zeros_like(sub.bias.value)
    layer.forward(B.asarray(np.random.RandomState(3).randn(2, 4, 3)))
    a = val(layer.attention_weights)
    for i in range(4):
        assert np.allclose(a[:, i, :i + 1], 1.0 / (i + 1), atol = 1e-12)


def test_length_one_gives_weight_one_and_the_value():
    layer = make('attn', True)
    x     = np.random.RandomState(1).randn(2, 1, 4)
    y     = val(layer.forward(B.asarray(x)))
    w, b  = weights_of(layer, 'value')
    assert np.all(val(layer.attention_weights) == 1.0)
    assert np.allclose(y, x @ w + b, atol = 1e-12)


def test_any_sequence_length_and_attention_weights_is_replaced_each_pass():
    layer = make('mha', True, shape = (6, 4))
    rng   = np.random.RandomState(4)
    layer.forward(B.asarray(rng.randn(2, 6, 4)))
    first = val(layer.attention_weights).copy()
    layer.forward(B.asarray(rng.randn(3, 9, 4)))
    assert val(layer.attention_weights).shape == (3, 2, 9, 9)
    assert first.shape == (2, 2, 6, 6)


def test_inputs_scaled_by_one_thousand_stay_finite_and_warning_free():
    for causal in (False, True):
        layer = make('mha', causal)
        x     = B.asarray(np.random.RandomState(1).randn(2, 5, 4) * 1000)
        with np.errstate(divide = 'raise', over = 'raise', invalid = 'raise'):
            y = val(layer.forward(x))
            g = val(layer.backward(B.asarray(np.ones((2, 5, 4)))))
        assert np.all(np.isfinite(y)) and np.all(np.isfinite(g))
        assert np.all(np.isfinite(val(layer.attention_weights)))


def test_causal_output_does_not_depend_on_later_positions():
    layer = make('mha', True)
    rng   = np.random.RandomState(2)
    x     = rng.randn(2, 5, 4)
    y1    = val(layer.forward(B.asarray(x)))
    x2    = x.copy(); x2[:, 3:] = rng.randn(2, 2, 4)
    y2    = val(layer.forward(B.asarray(x2)))
    assert np.array_equal(y1[:, :3], y2[:, :3])


def test_float32_in_gives_float32_out():
    previous = B.floatx()
    B.set_floatx('float32')
    try:
        for kind in ('attn', 'mha'):
            for causal in (False, True):
                layer = make(kind, causal)
                y     = layer.forward(B.asarray(np.ones((2, 5, 4), dtype = np.float32)))
                assert B.dtype(y) == 'float32' and B.dtype(layer.attention_weights) == 'float32'
                g = layer.backward(B.asarray(np.ones((2, 5, 4), dtype = np.float32)))
                assert B.dtype(g) == 'float32'
    finally:
        B.set_floatx(previous)


# ------------------------------------------------------------------ backward

@pytest.mark.parametrize('causal', [False, True])
@pytest.mark.parametrize('kind, units', [('attn', None), ('attn', 3), ('mha', None)])
def test_backward_matches_central_differences(kind, units, causal):
    layer = make(kind, causal, units = units)
    rng   = np.random.RandomState(6)
    x     = rng.randn(2, 5, 4)
    r     = rng.randn(*val(layer.forward(B.asarray(x))).shape)

    def loss():
        return float(np.sum(val(layer.forward(B.asarray(x))) * r))

    layer.forward(B.asarray(x))
    back = layer.backward(B.asarray(r))
    assert_gradients_close(back, numerical_gradient(loss, x), atol = 1e-6)
    for p in layer.parameters():
        layer.forward(B.asarray(x))
        layer.backward(B.asarray(r))
        assert_gradients_close(p.grad, numerical_parameter_gradient(loss, p), atol = 1e-6)


def test_backward_of_a_frozen_layer_returns_the_input_gradient_and_sets_no_parameter_gradient():
    layer = make('mha', True)
    layer.trainable = False
    x = np.random.RandomState(1).randn(2, 5, 4)
    layer.forward(B.asarray(x))
    back = layer.backward(B.asarray(np.ones((2, 5, 4))))
    assert tuple(B.shape(back)) == (2, 5, 4)
    assert all(p.grad is None for p in layer.parameters())


def test_causal_gradient_for_later_inputs_is_exactly_zero():
    layer = make('attn', True)
    x     = np.random.RandomState(1).randn(1, 5, 4)
    layer.forward(B.asarray(x))
    g = np.zeros((1, 5, 4)); g[0, 2] = 1.0
    assert np.all(val(layer.backward(B.asarray(g)))[0, 3:] == 0.0)


@pytest.mark.parametrize('kind', ['attn', 'multi'])
def test_changing_attention_weights_does_not_change_the_backward_pass(kind):
    layer = make(kind, False)
    x     = B.asarray(np.random.RandomState(2).randn(2, 5, 4))
    g     = B.asarray(np.random.RandomState(4).randn(2, 5, 4))
    layer.forward(x)
    expected = val(layer.backward(g)).copy()
    layer.forward(x)
    shown = val(layer.attention_weights).copy()
    layer.attention_weights[...] = 0.0
    assert np.array_equal(val(layer.backward(g)), expected)
    layer.forward(x)
    assert np.array_equal(val(layer.attention_weights), shown)
