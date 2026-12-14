# -*- coding: utf-8 -*-
"""Unit tests of GELU, SiLU, LayerNormalization and RMSNorm. Inputs go through the backend and results are read with
B.to_numpy, so the tests do not depend on the active backend. Expected values are hand-calculated."""

import math

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.activations import ActivationFunction
from ztlearn.dl.layers import LayerNormalization, RMSNorm


def val(x):
    return np.asarray(B.to_numpy(x))


def build(layer, shape):
    layer.name = 'layer_1'
    layer.build(shape)
    return layer


def test_gelu_and_silu_known_values():
    x = B.asarray([-1.0, 0.0, 1.0])
    assert np.allclose(val(ActivationFunction('gelu').forward(x)),  [-0.15865525393145707, 0.0, 0.8413447460685429], atol = 1e-12)
    assert np.allclose(val(ActivationFunction('silu').forward(x)),  [-0.2689414213699951, 0.0, 0.7310585786300049], atol = 1e-12)
    assert np.allclose(val(ActivationFunction('swish').forward(x)), val(ActivationFunction('silu').forward(x)), atol = 0)


def test_swish_is_silu_and_activations_are_elementwise():
    assert ActivationFunction('swish').name == 'SiLU'
    assert ActivationFunction('gelu').name == 'GELU'
    assert ActivationFunction('gelu').is_elementwise and ActivationFunction('silu').is_elementwise


@pytest.mark.parametrize('name', ['gelu', 'silu'])
def test_derivative_matches_central_differences(name):
    f  = ActivationFunction(name)
    xs = np.linspace(-4, 4, 41)
    h  = 1e-6
    d  = (val(f.forward(B.asarray(xs + h))) - val(f.forward(B.asarray(xs - h)))) / (2 * h)
    assert np.allclose(val(f.backward(B.asarray(xs), B.ones_like(B.asarray(xs)))), d, atol = 1e-7)


@pytest.mark.parametrize('name', ['gelu', 'silu'])
def test_finite_on_large_inputs(name):
    f = ActivationFunction(name)
    x = B.asarray(np.linspace(-1000, 1000, 2001))
    assert np.all(np.isfinite(val(f.forward(x))))
    assert np.all(np.isfinite(val(f.backward(x, B.ones_like(x)))))


def test_layer_norm_known_values_and_parameters():
    layer = build(LayerNormalization(), (4,))
    y     = val(layer.forward(B.asarray([[1.0, 2.0, 3.0, 4.0]])))
    assert np.allclose(y, [[-1.3416, -0.4472, 0.4472, 1.3416]], atol = 5e-5)
    assert [p.name for p in layer.parameters()] == ['layer_1/gamma', 'layer_1/beta']
    assert val(layer.gamma.value).shape == (4,)


def test_rmsnorm_known_values_and_one_parameter():
    layer = build(RMSNorm(), (2,))
    y     = val(layer.forward(B.asarray([[3.0, 4.0]])))
    assert np.allclose(y, [[0.8485, 1.1314]], atol = 5e-5)
    assert len(layer.parameters()) == 1


@pytest.mark.parametrize('cls', [LayerNormalization, RMSNorm])
def test_backward_matches_central_differences_on_3d_input(cls):
    rng   = np.random.RandomState(0)
    x     = rng.randn(2, 3, 5)
    r     = rng.randn(2, 3, 5)
    layer = build(cls(), (3, 5))
    layer.gamma.value = B.asarray(rng.randn(5))

    def loss(a):
        return float(np.sum(val(layer.forward(B.asarray(a))) * r))

    layer.forward(B.asarray(x))
    dx = val(layer.backward(B.asarray(r)))
    h  = 1e-6
    num = np.zeros_like(x)
    for i in np.ndindex(*x.shape):
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        num[i] = (loss(xp) - loss(xm)) / (2 * h)
    assert np.allclose(dx, num, atol = 1e-6)

    layer.forward(B.asarray(x))
    layer.backward(B.asarray(r))
    assert val(layer.gamma.grad).shape == (5,)


def test_layer_norm_gradients_finite_on_zero_and_constant_rows():
    for cls in (LayerNormalization, RMSNorm):
        layer = build(cls(), (4,))
        x     = B.asarray([[0.0, 0.0, 0.0, 0.0], [2.0, 2.0, 2.0, 2.0]])
        assert np.all(np.isfinite(val(layer.forward(x))))
        assert np.all(np.isfinite(val(layer.backward(B.ones_like(x)))))


def test_frozen_layer_sets_no_parameter_gradient():
    layer = build(LayerNormalization(), (4,))
    layer.trainable = False
    x = B.asarray([[1.0, 2.0, 3.0, 5.0]])
    layer.forward(x)
    layer.backward(B.ones_like(x))
    assert layer.gamma.grad is None and layer.beta.grad is None


@pytest.mark.parametrize('cls', [LayerNormalization, RMSNorm])
@pytest.mark.parametrize('bad', [0, -1.0, float('nan'), 'a', None, [1.0], True, False])
def test_bad_eps_raises(cls, bad):
    with pytest.raises(ValueError):
        cls(eps = bad)


@pytest.mark.parametrize('cls', [LayerNormalization, RMSNorm])
@pytest.mark.parametrize('bad', [np.bool_(True), np.bool_(False), np.float32(0), np.int64(-1),
                                 np.float32('nan'), float('inf'), np.float64('inf')])
def test_bad_numpy_and_infinite_eps_raise(cls, bad):
    with pytest.raises(ValueError):
        cls(eps = bad)


@pytest.mark.parametrize('cls', [LayerNormalization, RMSNorm])
@pytest.mark.parametrize('good', [np.float32(1e-5), np.float64(1e-5), np.int64(1), np.float16(0.5), 2, 1e-3])
@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_numpy_scalar_eps_accepted_and_dtype_kept(cls, good, dtype):
    previous = B.floatx()
    B.set_floatx(dtype)
    try:
        layer = build(cls(eps = good), (4,))
    finally:
        B.set_floatx(previous)
    assert type(layer.eps) is float and layer.eps > 0
    x = B.asarray([[1.0, 2.0, 3.0, 5.0], [0.5, -1.0, 2.0, 4.0]], dtype = dtype)
    out = layer.forward(x)
    assert str(val(out).dtype) == dtype
