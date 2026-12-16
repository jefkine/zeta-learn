# -*- coding: utf-8 -*-
"""Unit tests of FeedForward, TransformerBlock, PositionalEmbedding and PositionalEncoding. Inputs go through the backend and
results are read with B.to_numpy. Expected values come from plain Python loops and central differences."""

import math

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.dl.layers import FeedForward, TransformerBlock, PositionalEmbedding, PositionalEncoding, Stack, Dense, Activation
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


def sinusoid(length, features):
    table = [[0.0] * features for _ in range(length)]
    for t in range(length):
        for c in range(features):
            angle = t / 10000.0 ** ((c - c % 2) / features)
            table[t][c] = math.sin(angle) if c % 2 == 0 else math.cos(angle)
    return np.array(table)


def check_gradients(layer, x, atol = 1e-6):
    B.set_floatx('float64')
    rng    = np.random.RandomState(5)
    weight = rng.randn(*val(layer.forward(B.asarray(x, dtype = 'float64'))).shape)

    def loss():
        return float(np.sum(val(layer.forward(B.asarray(x, dtype = 'float64'))) * weight))

    layer.forward(B.asarray(x, dtype = 'float64'))
    dx = val(layer.backward(B.asarray(weight, dtype = 'float64')))
    grads = {p.name: val(p.grad) for p in layer.parameters()}
    assert_gradients_close(dx, numerical_gradient(loss, x), atol = atol)
    for p in layer.parameters():
        assert_gradients_close(grads[p.name], numerical_parameter_gradient(loss, p), atol = atol)


@pytest.fixture(autouse = True)
def float64():
    previous = B.floatx()
    B.set_floatx('float64')
    yield
    B.set_floatx(previous)


def test_feedforward_structure_and_default_hidden_size():
    layer = build(FeedForward(), (6, 8))
    assert [p.name for p in layer.parameters()] == ['layer_1/hidden/weights', 'layer_1/hidden/bias', 'layer_1/output/weights', 'layer_1/output/bias']
    assert [tuple(B.shape(p.value)) for p in layer.parameters()] == [(8, 32), (1, 32), (32, 8), (1, 8)]
    assert layer.output_shape == (6, 8)


def test_feedforward_matches_a_stack_of_dense_activation_dense():
    layer = build(FeedForward(units = 5, activation = 'relu'), (3, 4))
    randomise(layer, 1)
    stack = build(Stack(Dense(5), Activation('relu'), Dense(4)), (3, 4), 'stack_1')
    for mine, theirs in zip(layer.parameters(), stack.parameters()):
        theirs.value = B.copy(mine.value)
    x = B.asarray(np.random.RandomState(2).randn(2, 3, 4), dtype = 'float64')
    assert np.allclose(val(layer.forward(x)), val(stack.forward(x)), atol = 1e-12)


def test_feedforward_gradients():
    layer = build(FeedForward(units = 5), (3, 4))
    randomise(layer, 3)
    check_gradients(layer, np.random.RandomState(4).randn(2, 3, 4))


@pytest.mark.parametrize('kwargs', [{'num_heads': 0}, {'num_heads': True}, {'num_heads': 2, 'units': 0}, {'num_heads': 2, 'units': True},
                                    {'num_heads': 2, 'dropout': 1.0}, {'num_heads': 2, 'dropout': True}, {'num_heads': 2, 'causal': 1},
                                    {'num_heads': 2, 'normalization': 'batch'}, {'num_heads': 2, 'activation': 'nope'}])
def test_block_constructor_errors_are_value_errors(kwargs):
    with pytest.raises(ValueError):
        TransformerBlock(**kwargs)


def test_feedforward_unknown_activation_is_a_value_error():
    with pytest.raises(ValueError, match = 'activation'):
        FeedForward(activation = 'nope')


def test_block_structure():
    block = build(TransformerBlock(2), (6, 8))
    assert [s.name for s in block.sublayers()] == ['layer_1/norm_1', 'layer_1/attention', 'layer_1/norm_2', 'layer_1/feed_forward']
    assert len(block.parameters()) == 16
    assert len(build(TransformerBlock(2, normalization = 'rms'), (6, 8)).parameters()) == 14
    dropped = build(TransformerBlock(2, dropout = 0.1), (6, 8))
    assert [s.name.split('/')[-1] for s in dropped.sublayers()][-2:] == ['dropout_1', 'dropout_2']
    with pytest.raises(ValueError, match = 'num_heads'):
        build(TransformerBlock(3), (6, 8))


def test_block_with_zero_output_weights_is_the_identity_and_attention_weights():
    block = build(TransformerBlock(2), (4, 8))
    randomise(block, 6)
    assert block.attention_weights is None
    for p in block.parameters():
        if '/attention/output/' in p.name or '/feed_forward/output/' in p.name:
            p.value = B.zeros_like(p.value)
    x = np.random.RandomState(7).randn(2, 4, 8)
    assert np.allclose(val(block.forward(B.asarray(x, dtype = 'float64'))), x, atol = 1e-12)
    assert tuple(B.shape(block.attention_weights)) == (2, 2, 4, 4)
    with pytest.raises(AttributeError):
        block.attention_weights = None


@pytest.mark.parametrize('normalization', ['layer', 'rms'])
@pytest.mark.parametrize('causal', [False, True])
def test_block_gradients(normalization, causal):
    block = build(TransformerBlock(2, causal = causal, normalization = normalization), (3, 4))
    randomise(block, 8)
    check_gradients(block, np.random.RandomState(9).randn(2, 3, 4))


def test_block_causal_output_ignores_later_input():
    block = build(TransformerBlock(2, causal = True), (5, 4))
    randomise(block, 10)
    x = np.random.RandomState(11).randn(1, 5, 4)
    y = x.copy()
    y[:, 3:] += 1.0
    out_x = val(block.forward(B.asarray(x, dtype = 'float64')))
    out_y = val(block.forward(B.asarray(y, dtype = 'float64')))
    assert np.array_equal(out_x[:, :3], out_y[:, :3])


def test_block_dropout_acts_only_in_training():
    block = build(TransformerBlock(2, dropout = 0.5), (4, 4))
    randomise(block, 12)
    x = B.asarray(np.random.RandomState(13).randn(2, 4, 4), dtype = 'float64')
    plain = val(block.forward(x, training = False))
    assert np.array_equal(plain, val(block.forward(x, training = False)))
    B.seed(1)
    assert not np.allclose(plain, val(block.forward(x, training = True)))
    assert block.dropout_1_layer.mask is not None and block.dropout_2_layer.mask is not None


def test_positional_encoding_matches_loops_and_has_no_parameters():
    layer = build(PositionalEncoding(), (7, 5))
    assert layer.parameters() == [] and layer.buffers() == {}
    for length in (1, 7, 20):
        zero = B.zeros((2, length, 5), dtype = 'float64')
        out  = val(layer.forward(zero))
        assert np.allclose(out[0], sinusoid(length, 5), atol = 1e-12) and np.array_equal(out[0], out[1])
    g = B.asarray(np.random.RandomState(1).randn(2, 3, 5), dtype = 'float64')
    assert np.array_equal(val(layer.backward(g)), val(g))


def test_positional_encoding_keeps_float32():
    B.set_floatx('float32')
    layer = build(PositionalEncoding(), (4, 6))
    out   = layer.forward(B.zeros((1, 4, 6)))
    assert B.dtype(out) == 'float32'
    assert np.allclose(val(out)[0], sinusoid(4, 6), atol = 1e-6)


def test_positional_embedding_rows_gradient_and_errors():
    layer = build(PositionalEmbedding(max_length = 6), (4, 3))
    randomise(layer, 14)
    assert tuple(B.shape(layer.weights.value)) == (6, 3)
    x   = np.random.RandomState(15).randn(2, 4, 3)
    out = val(layer.forward(B.asarray(x, dtype = 'float64')))
    assert np.allclose(out, x + val(layer.weights.value)[:4], atol = 1e-12)

    g  = np.random.RandomState(16).randn(2, 4, 3)
    dx = val(layer.backward(B.asarray(g, dtype = 'float64')))
    assert np.array_equal(dx, g)
    expected = np.zeros((6, 3))
    expected[:4] = g.sum(axis = 0)
    assert np.allclose(val(layer.weights.grad), expected, atol = 1e-12)

    shorter = layer.forward(B.asarray(x[:, :2], dtype = 'float64'))
    assert tuple(B.shape(shorter)) == (2, 2, 3)
    with pytest.raises(ValueError, match = '7'):
        layer.forward(B.zeros((1, 7, 3), dtype = 'float64'))
    with pytest.raises(ValueError, match = 'max_length'):
        build(PositionalEmbedding(max_length = 3), (4, 3))
    with pytest.raises(ValueError, match = 'max_length'):
        PositionalEmbedding(max_length = True)


def test_positional_embedding_frozen_sets_no_gradient():
    layer = build(PositionalEmbedding(), (3, 2))
    layer.trainable = False
    x = B.zeros((1, 3, 2), dtype = 'float64')
    layer.forward(x)
    assert layer.backward(x) is x
    assert layer.weights.grad is None
