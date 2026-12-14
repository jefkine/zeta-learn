# -*- coding: utf-8 -*-
"""Verifier gap tests for FEAT-003."""
import warnings
import numpy as np
import pytest
from ztlearn import backend as B
from ztlearn.activations import ActivationFunction
from ztlearn.dl.layers import LayerNormalization, RMSNorm, Dense, Residual
from ztlearn.dl.models import Sequential


@pytest.fixture(autouse=True)
def restore():
    yield
    B.set_backend('numpy'); B.set_floatx('float32'); B.set_differentiation('manual')


def N(x):
    return np.array(B.to_numpy(x))


def test_unknown_activation_message_lists_new_names():
    with pytest.raises(Exception) as e:
        ActivationFunction('nope')
    m = str(e.value)
    assert 'gelu' in m and 'silu' in m and 'swish' in m


def test_swish_name():
    assert ActivationFunction('swish').name == 'SiLU'
    assert ActivationFunction('gelu').name == 'GELU'


@pytest.mark.parametrize('name', ['gelu', 'silu'])
def test_extreme_warning_free_derivative(name):
    B.set_floatx('float32')
    x = np.linspace(-1000, 1000, 4001).astype('float32')
    f = ActivationFunction(name)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with np.errstate(divide='raise', over='raise', invalid='raise'):
            y = f.forward(x)
            d = f.backward(x, np.ones_like(x))
    assert np.isfinite(y).all() and np.isfinite(d).all()
    assert y.dtype == np.float32 and d.dtype == np.float32


@pytest.mark.parametrize('cls', [LayerNormalization, RMSNorm])
@pytest.mark.parametrize('eps', [np.float32(1e-5), np.float64(1e-5), np.int64(1)])
def test_numpy_scalar_eps(cls, eps):
    # spec: eps must be a number > 0; numpy scalars are numbers
    cls(eps=eps)


@pytest.mark.parametrize('cls', [LayerNormalization, RMSNorm])
@pytest.mark.parametrize('eps', [0, -1e-5, float('nan'), 'a', None, [1], True, False])
def test_bad_eps(cls, eps):
    with pytest.raises(ValueError):
        cls(eps=eps)


def test_layernorm_large_offset_f64():
    B.set_floatx('float64')
    l = LayerNormalization(); l.build((4,))
    x = np.array([[1e6 + 1, 1e6 + 2, 1e6 + 3, 1e6 + 4]])
    y = N(l.forward(x))
    assert np.allclose(y, [[-1.3416, -0.4472, 0.4472, 1.3416]], atol=1e-4)


@pytest.mark.parametrize('cls', [LayerNormalization, RMSNorm])
def test_d1_and_rebuild_and_frozen(cls):
    B.set_floatx('float64')
    l = cls(); l.build((1,))
    x = np.array([[2.0], [-3.0]])
    y = N(l.forward(x))
    if cls is RMSNorm:
        assert np.allclose(y, x / np.sqrt(x * x + l.eps))
    else:
        assert np.allclose(y, 0.0)
    l.build((3, 6))
    assert all(p.value.shape == (6,) for p in l.parameters())
    l.trainable = False
    x = np.random.RandomState(0).randn(2, 3, 6)
    l.forward(x)
    g = l.backward(np.ones((2, 3, 6)))
    assert g.shape == (2, 3, 6)
    assert all(p.grad is None for p in l.parameters())


@pytest.mark.parametrize('cls', [LayerNormalization, RMSNorm])
def test_zero_row_grad(cls):
    B.set_floatx('float64')
    l = cls(); l.build((4,))
    x = np.zeros((2, 4)); x[1] = 5.0
    y = l.forward(x)
    g = l.backward(np.random.RandomState(1).randn(2, 4))
    assert np.isfinite(N(y)).all() and np.isfinite(N(g)).all()


@pytest.mark.parametrize('backend', ['numpy', 'torch'])
@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_model_float32_trains(backend, mode):
    if backend == 'torch':
        pytest.importorskip('torch')
    B.set_backend(backend); B.set_floatx('float32'); B.set_differentiation(mode); B.seed(0)
    m = Sequential(init_method='he_uniform')
    m.add(Dense(8, input_shape=(6,)))
    m.add(Residual(LayerNormalization(), Dense(8, activation='silu'), Dense(8)))
    m.add(RMSNorm())
    m.add(Dense(2, activation='softmax'))
    m.compile(loss='categorical_crossentropy', optimizer='adam')
    rs = np.random.RandomState(0)
    X = rs.randn(32, 6).astype('float32')
    Y = np.eye(2, dtype='float32')[(X[:, 0] > 0).astype(int)]
    first, _a = m.train_on_batch(X, Y)
    for _ in range(40):
        loss, _a = m.train_on_batch(X, Y)
    assert loss < first
    names = [p.name for p in m.parameters()]
    assert len(set(names)) == len(names)
