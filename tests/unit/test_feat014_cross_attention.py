# -*- coding: utf-8 -*-
"""Unit tests of CrossAttention and DecoderBlock. Inputs go through the backend and results are read with B.to_numpy.
Expected values come from numpy formulas written here and central differences."""

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.dl.layers import CrossAttention, DecoderBlock, Dense, Stack, Residual
from gradcheck import numerical_gradient, numerical_parameter_gradient, assert_gradients_close


def val(x):
    return np.asarray(B.to_numpy(x))


def arr(x):
    return B.asarray(x, dtype = 'float64')


def build(layer, shapes, name = 'layer_1'):
    layer.name = name
    layer.build(shapes)
    rng = np.random.RandomState(3)
    for p in layer.parameters():
        p.value = arr(rng.uniform(-1, 1, tuple(B.shape(p.value))))
    return layer


def softmax(s):
    e = np.exp(s - s.max(axis = -1, keepdims = True))
    return e / e.sum(axis = -1, keepdims = True)


def weights_of(layer):
    return {p.name: val(p.value) for p in layer.parameters()}


def reference_cross(layer, x, c, heads):
    w = weights_of(layer)
    n = layer.name

    def dense(name, a):
        return a @ w[n + '/' + name + '/weights'] + w[n + '/' + name + '/bias']

    def split(a):
        return a.reshape(a.shape[0], a.shape[1], heads, -1).transpose(0, 2, 1, 3)

    q, k, v = split(dense('query', x)), split(dense('key', c)), split(dense('value', c))
    a       = softmax(q @ k.transpose(0, 1, 3, 2) / np.sqrt(q.shape[-1]))
    o       = (a @ v).transpose(0, 2, 1, 3).reshape(x.shape[0], x.shape[1], -1)
    return dense('output', o), a


@pytest.fixture
def pair():
    rng = np.random.RandomState(1)
    return rng.randn(3, 5, 8), rng.randn(3, 7, 6)


def test_cross_attention_structure_and_shapes():
    layer = build(CrossAttention(2), [(5, 8), (7, 6)])
    assert [p.name for p in layer.parameters()] == ['layer_1/{}/{}'.format(s, t) for s in ('query', 'key', 'value', 'output') for t in ('weights', 'bias')]
    assert [tuple(B.shape(p.value)) for p in layer.parameters()][2] == (6, 8)
    assert layer.input_shape == ((5, 8), (7, 6)) and layer.output_shape == (5, 8)
    assert layer.attention_weights is None
    assert layer._parameters == []
    assert not hasattr(layer, 'start_cache')


@pytest.mark.parametrize('lengths', [(5, 7), (2, 11), (4, 1), (1, 3)])
def test_cross_attention_forward_matches_the_formula(lengths):
    layer = build(CrossAttention(2), [(5, 8), (7, 6)])
    rng   = np.random.RandomState(2)
    x, c  = rng.randn(2, lengths[0], 8), rng.randn(2, lengths[1], 6)
    out   = val(layer.forward([arr(x), arr(c)]))
    want, weights = reference_cross(layer, x, c, 2)
    assert np.allclose(out, want, atol = 1e-10)
    assert np.allclose(val(layer.attention_weights), weights, atol = 1e-10)
    assert layer.attention_weights.shape == (2, 2, lengths[0], lengths[1])
    assert np.allclose(val(layer.attention_weights).sum(axis = -1), 1.0)


def test_cross_attention_gradients_match_finite_differences(pair):
    x, c   = pair
    layer  = build(CrossAttention(4), [(5, 8), (7, 6)])
    weight = np.random.RandomState(5).randn(3, 5, 8)

    def run(a, b):
        return float(np.sum(val(layer.forward([arr(a), arr(b)])) * weight))

    layer.forward([arr(x), arr(c)])
    gx, gc = layer.backward(arr(weight))
    assert isinstance(layer.backward(arr(weight)), list)
    grads = {p.name: val(p.grad) for p in layer.parameters()}
    assert_gradients_close(val(gx), numerical_gradient(lambda: run(x, c), x), atol = 1e-6)
    assert_gradients_close(val(gc), numerical_gradient(lambda: run(x, c), c), atol = 1e-6)
    for p in layer.parameters():
        assert_gradients_close(grads[p.name], numerical_parameter_gradient(lambda: run(x, c), p), atol = 1e-6)


def test_cross_attention_errors(pair):
    x, c = pair
    with pytest.raises(ValueError, match = 'num_heads'):
        CrossAttention(0)
    with pytest.raises(ValueError, match = r'\(T, D\).*\(S, C\)'):
        CrossAttention(2).build((5, 8))
    with pytest.raises(ValueError, match = 'must divide'):
        CrossAttention(3).build([(5, 8), (7, 6)])
    layer = build(CrossAttention(2), [(5, 8), (7, 6)])
    with pytest.raises(ValueError, match = r'\[x, context\]'):
        layer.forward(arr(x))
    with pytest.raises(ValueError, match = '3.*4'):
        layer.forward([arr(x), arr(np.zeros((4, 7, 6)))])
    assert val(layer.forward([arr(x), arr(c)])).shape == x.shape


@pytest.mark.parametrize('container', [Stack, Residual])
def test_containers_refuse_a_two_input_layer(container):
    with pytest.raises(ValueError):
        container(Dense(8), CrossAttention(2), input_shape = (5, 8)).build((5, 8))


@pytest.mark.parametrize('normalization', ['layer', 'rms'])
def test_decoder_block_forward_follows_the_three_lines(pair, normalization):
    x, c  = pair
    block = build(DecoderBlock(2, normalization = normalization), [(5, 8), (7, 6)])
    assert [s.name for s in block.sublayers()] == ['layer_1/' + n for n in ('norm_1', 'attention', 'norm_2', 'cross_attention', 'norm_3', 'feed_forward')]
    assert block._parameters == [] and block.output_shape == (5, 8)
    assert block.attention_weights is None and block.cross_attention_weights is None
    out = val(block.forward([arr(x), arr(c)]))
    n1, at, n2, cr, n3, ff = block.sublayers()
    a = arr(x) + at.forward(n1.forward(arr(x)))
    b = a + cr.forward([n2.forward(a), arr(c)])
    y = b + ff.forward(n3.forward(b))
    assert np.allclose(out, val(y), atol = 1e-12)
    assert block.cross_attention_weights.shape == (3, 2, 5, 7) and block.attention_weights.shape == (3, 2, 5, 5)


def test_decoder_block_is_causal_in_x_and_open_in_the_context(pair):
    x, c  = pair
    block = build(DecoderBlock(2), [(5, 8), (7, 6)])
    base  = val(block.forward([arr(x), arr(c)]))
    x2    = x.copy()
    x2[:, 3:] += 1.0
    assert np.allclose(val(block.forward([arr(x2), arr(c)]))[:, :3], base[:, :3], atol = 1e-12)
    c2    = c.copy()
    c2[:, 6] += 1.0
    assert np.all(np.abs(val(block.forward([arr(x), arr(c2)])) - base).max(axis = (0, 2)) > 1e-8)


@pytest.mark.parametrize('normalization', ['layer', 'rms'])
def test_decoder_block_gradients_match_finite_differences(pair, normalization):
    x, c   = pair
    block  = build(DecoderBlock(2, units = 5, normalization = normalization), [(5, 8), (7, 6)])
    weight = np.random.RandomState(5).randn(3, 5, 8)

    def run():
        return float(np.sum(val(block.forward([arr(x), arr(c)])) * weight))

    block.forward([arr(x), arr(c)])
    gx, gc = block.backward(arr(weight))
    grads  = {p.name: val(p.grad) for p in block.parameters()}
    assert_gradients_close(val(gx), numerical_gradient(run, x), atol = 1e-6)
    assert_gradients_close(val(gc), numerical_gradient(run, c), atol = 1e-6)
    for p in block.parameters():
        assert_gradients_close(grads[p.name], numerical_parameter_gradient(run, p), atol = 1e-6)


def test_decoder_block_with_dropout_has_three_dropout_sublayers_and_checks_arguments():
    block = build(DecoderBlock(2, dropout = 0.2), [(5, 8), (7, 6)])
    assert [s.name.split('/')[-1] for s in block.sublayers()][-3:] == ['dropout_1', 'dropout_2', 'dropout_3']
    with pytest.raises(ValueError, match = 'dropout'):
        DecoderBlock(2, dropout = 1.0)
    with pytest.raises(ValueError, match = 'normalization'):
        DecoderBlock(2, normalization = 'batch')
    with pytest.raises(ValueError, match = r'\(S, C\)'):
        DecoderBlock(2).build((5, 8))


def test_rebuilding_clears_the_attention_weights_and_makes_new_parameters(pair):
    x, c  = pair
    layer = build(CrossAttention(2), [(5, 8), (7, 6)])
    layer.forward([arr(x), arr(c)])
    old = layer.parameters()
    layer.build([(5, 8), (7, 6)])
    assert layer.attention_weights is None and all(a is not b for a, b in zip(old, layer.parameters()))
