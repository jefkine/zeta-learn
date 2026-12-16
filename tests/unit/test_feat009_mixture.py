# -*- coding: utf-8 -*-
"""Unit tests of MixtureOfExperts and of the feed_forward argument of TransformerBlock. Inputs go through the backend and results are
read with B.to_numpy. Expected values come from plain numpy loops over the layer's own weights and from central differences."""

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.dl.layers import MixtureOfExperts, TransformerBlock, FeedForward, Dense
from gradcheck import numerical_gradient, numerical_parameter_gradient, assert_gradients_close


def val(x):
    return np.asarray(B.to_numpy(x))


def build(layer, shape, seed = 1, name = 'layer_1'):
    layer.name = name
    layer.build(shape)
    rng = np.random.RandomState(seed)
    for p in layer.parameters():
        p.value = B.asarray(rng.uniform(-1, 1, tuple(B.shape(p.value))), B.dtype(p.value))
    return layer


def weights_of(layer, prefix):
    return {p.name[len(layer.name) + 1:]: val(p.value) for p in layer.parameters() if p.name.startswith(layer.name + '/' + prefix)}


def gelu(x):
    return np.vectorize(__import__('math').erf)(x / np.sqrt(2)) * 0.5 * x + 0.5 * x


def reference(layer, x, top_k):
    scores = x @ val(layer.gate_layer.parameters()[0].value) + val(layer.gate_layer.parameters()[1].value)
    order  = np.argsort(-scores, axis = -1, kind = 'stable')
    kept   = np.zeros_like(scores, dtype = bool)
    np.put_along_axis(kept, order[..., :top_k if top_k else scores.shape[-1]], True, axis = -1)
    shifted = np.where(kept, scores - scores.max(axis = -1, keepdims = True), 0.0)
    w       = np.where(kept, np.exp(shifted), 0.0)
    w       = w / w.sum(axis = -1, keepdims = True)
    y       = 0
    for i, expert in enumerate(layer.expert_layers):
        (w1, b1, w2, b2) = [val(p.value) for p in expert.parameters()]
        y = y + w[..., i:i + 1] * (gelu(x @ w1 + b1) @ w2 + b2)
    return y, w


@pytest.mark.parametrize('shape', [(3, 4), (2, 3, 4), (2, 2, 3, 4)])
@pytest.mark.parametrize('top_k', [None, 1, 2, 3])
def test_forward_matches_a_numpy_reference(shape, top_k):
    layer = build(MixtureOfExperts(3, top_k = top_k, units = 5), shape[1:])
    x     = np.random.RandomState(2).randn(*shape)
    out   = val(layer.forward(B.asarray(x, dtype = 'float64')))
    y, w  = reference(layer, x, top_k)
    assert out.shape == shape
    assert np.allclose(out, y, atol = 1e-10)
    assert np.allclose(val(layer.gate_weights), w, atol = 1e-10)


def test_structure_and_names():
    layer = build(MixtureOfExperts(2, units = 3), (4, 5))
    assert [s.name for s in layer.sublayers()] == ['layer_1/gate', 'layer_1/expert_0', 'layer_1/expert_1']
    assert layer.parameters()[0].name == 'layer_1/gate/weights'
    assert tuple(B.shape(layer.parameters()[0].value)) == (5, 2)
    assert layer.parameters()[2].name == 'layer_1/expert_0/hidden/weights'
    assert layer.output_shape == (4, 5)
    assert layer.gate_weights is None


def test_top_k_keeps_exactly_k_and_ties_go_to_the_lower_index():
    layer = build(MixtureOfExperts(4, top_k = 2), (3, 4))
    for p in layer.gate_layer.parameters():
        p.value = B.zeros_like(p.value)
    layer.forward(B.asarray(np.random.RandomState(3).randn(2, 3, 4), dtype = 'float64'))
    w = val(layer.gate_weights)
    assert np.array_equal(w[..., 2:], np.zeros_like(w[..., 2:]))
    assert np.allclose(w[..., :2], 0.5)


def test_gate_weights_are_a_copy():
    layer = build(MixtureOfExperts(3, top_k = 2), (3, 4))
    x     = B.asarray(np.random.RandomState(3).randn(2, 3, 4), dtype = 'float64')
    g     = B.asarray(np.random.RandomState(4).randn(2, 3, 4), dtype = 'float64')
    layer.forward(x)
    first = val(layer.backward(g)).copy()
    layer.gate_weights = B.zeros_like(layer.gate_weights)
    assert np.allclose(val(layer.backward(g)), first)


def test_one_expert_equals_that_expert():
    layer = build(MixtureOfExperts(1, units = 3), (3, 4))
    x     = B.asarray(np.random.RandomState(3).randn(2, 3, 4), dtype = 'float64')
    out   = val(layer.forward(x))
    assert np.allclose(out, val(layer.expert_layers[0].forward(x)), atol = 1e-12)
    layer.backward(B.asarray(np.ones((2, 3, 4)), dtype = 'float64'))
    assert all(np.allclose(val(p.grad), 0, atol = 1e-12) for p in layer.gate_layer.parameters())


@pytest.mark.parametrize('top_k', [None, 1, 2])
@pytest.mark.parametrize('shape', [(3, 4), (2, 3, 4)])
def test_gradients_match_finite_differences(top_k, shape):
    layer  = build(MixtureOfExperts(3, top_k = top_k, units = 4), shape[1:], seed = 7)
    x      = np.random.RandomState(5).randn(*shape)
    weight = np.random.RandomState(6).randn(*shape)

    def loss():
        return float(np.sum(val(layer.forward(B.asarray(x, dtype = 'float64'))) * weight))

    layer.forward(B.asarray(x, dtype = 'float64'))
    dx    = val(layer.backward(B.asarray(weight, dtype = 'float64')))
    grads = {p.name: val(p.grad) for p in layer.parameters()}
    assert_gradients_close(dx, numerical_gradient(loss, x), atol = 1e-6)
    for p in layer.parameters():
        assert_gradients_close(grads[p.name], numerical_parameter_gradient(loss, p), atol = 1e-6)


@pytest.mark.parametrize('kwargs', [{'num_experts': 0}, {'num_experts': True}, {'num_experts': 2.0}, {'num_experts': 2, 'top_k': 0},
                                    {'num_experts': 2, 'top_k': 3}, {'num_experts': 2, 'top_k': True}, {'num_experts': 2, 'units': 0},
                                    {'num_experts': 2, 'activation': 'nope'}])
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        MixtureOfExperts(**kwargs)


def test_block_uses_the_given_feed_forward():
    moe   = MixtureOfExperts(2, top_k = 1, units = 4)
    block = build(TransformerBlock(2, feed_forward = moe), (3, 4), name = 'block_1')
    assert block.feed_forward_layer is moe
    assert 'block_1/feed_forward/gate/weights' in [p.name for p in block.parameters()]
    x = B.asarray(np.random.RandomState(3).randn(2, 3, 4), dtype = 'float64')
    assert val(block.forward(x)).shape == (2, 3, 4)
    assert val(block.backward(x)).shape == (2, 3, 4)


@pytest.mark.parametrize('kwargs', [{'feed_forward': 'x'}, {'feed_forward': Dense}, {'feed_forward': 3}, {'units': 4},
                                    {'activation': 'relu'}])
def test_block_argument_errors(kwargs):
    kwargs = dict(kwargs)
    if 'units' in kwargs or 'activation' in kwargs:
        kwargs['feed_forward'] = FeedForward()
    with pytest.raises(ValueError):
        TransformerBlock(2, **kwargs)


def test_block_refuses_a_feed_forward_that_changes_the_shape_and_stays_empty():
    block = TransformerBlock(2, feed_forward = Dense(5))
    block.name = 'block_1'
    with pytest.raises(ValueError, match = 'feed_forward'):
        block.build((3, 4))
    assert block.parameters() == [] and block.sublayers() == []
