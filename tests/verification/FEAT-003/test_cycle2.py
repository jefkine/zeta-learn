# -*- coding: utf-8 -*-
"""Verifier cycle 2 tests for FEAT-003: the eps check and a few behaviours around it."""
import fractions
import decimal
import inspect
import numpy as np
import pytest
from ztlearn import backend as B
from ztlearn.dl.layers import LayerNormalization, RMSNorm, Dense, LayerNormalization1D
from ztlearn.dl.layers import normalization as norm_module

CLASSES = [LayerNormalization, RMSNorm]


@pytest.fixture(autouse=True)
def restore():
    yield
    B.set_backend('numpy'); B.set_floatx('float32'); B.set_differentiation('manual')


# ---- spec section 9: accepted
@pytest.mark.parametrize('cls', CLASSES)
@pytest.mark.parametrize('eps', [1e-5, 1, 3, 0.5, 1e-300, 5e-324, np.float32(1e-5), np.float64(1e-5), np.float16(1e-3),
                                 np.int8(1), np.int64(1), np.uint16(2), np.longdouble(1e-5), fractions.Fraction(1, 1000)])
def test_accepts_positive_real(cls, eps):
    layer = cls(eps = eps)
    assert type(layer.eps) is float and layer.eps > 0
    assert layer.eps == float(eps)


# ---- spec section 9: rejected (every value spec or locked tests name, plus the numpy twins)
@pytest.mark.parametrize('cls', CLASSES)
@pytest.mark.parametrize('eps', [0, 0.0, -0.0, -1, -1e-5, float('nan'), float('-inf'), 'a', '1e-5', None, [1e-5], (1e-5,),
                                 True, False, np.float32(0), np.float32(-1e-5), np.float64('nan'), np.int64(0), np.int64(-1),
                                 np.float32('nan'), np.array(1e-5), np.array([1e-5]), 1j, complex(1, 0),
                                 decimal.Decimal('1e-5'), object(), {}, b'1', np.float64(-0.0), np.float32('-inf')])
def test_rejects_non_positive_or_non_number(cls, eps):
    with pytest.raises(ValueError):
        cls(eps = eps)


@pytest.mark.parametrize('cls', CLASSES)
@pytest.mark.parametrize('eps', [np.bool_(True), np.bool_(False)])
def test_numpy_bool_rejected(cls, eps):
    with pytest.raises(ValueError):
        cls(eps = eps)


@pytest.mark.parametrize('cls', CLASSES)
def test_default_eps_and_signature(cls):
    sig = inspect.signature(cls.__init__)
    assert list(sig.parameters) == ['self', 'eps']
    assert sig.parameters['eps'].default == (1e-5 if cls is LayerNormalization else 1e-6)


# ---- observations for unspecified inputs (recorded, not judged)
@pytest.mark.parametrize('cls', CLASSES)
def test_observe_inf(cls):
    with pytest.raises(ValueError):
        cls(eps = float('inf'))


def test_no_special_casing_in_check_eps():
    src = inspect.getsource(norm_module.check_eps)
    # general: decided by type class and value, no literal test inputs
    assert 'numbers.Real' in src
    assert 'np.' not in src and 'import' not in src


# ---- eps as numpy scalar behaves like the equal float, and does not change dtype
@pytest.mark.parametrize('cls', CLASSES)
@pytest.mark.parametrize('floatx', ['float32', 'float64'])
def test_numpy_scalar_eps_same_result_and_dtype(cls, floatx):
    B.set_floatx(floatx)
    x = np.random.RandomState(0).randn(3, 5).astype(floatx)
    out = []
    for e in (1e-3, np.float32(1e-3), np.float64(1e-3)):
        l = cls(eps = e); l.build((5,))
        y = np.array(B.to_numpy(l.forward(x)))
        assert y.dtype == np.dtype(floatx)
        out.append(y)
    # float32(1e-3) is not exactly 1e-3, so compare loosely; float64 must be identical
    assert np.array_equal(out[0], out[2])
    assert np.allclose(out[0], out[1], atol = 1e-6)


@pytest.mark.parametrize('cls', CLASSES)
def test_numpy_int_eps_gradients_finite_on_zero_row(cls):
    B.set_floatx('float64')
    l = cls(eps = np.int64(1)); l.build((4,))
    y = l.forward(np.zeros((2, 4)))
    g = l.backward(np.ones((2, 4)))
    assert np.isfinite(np.array(B.to_numpy(y))).all() and np.isfinite(np.array(B.to_numpy(g))).all()


def test_layernorm1d_still_unvalidated_and_unchanged():
    # spec: existing layers are not changed; LayerNormalization1D takes eps without validation
    LayerNormalization1D(eps = 0.0)


@pytest.mark.parametrize('cls', CLASSES)
@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_numpy_scalar_eps_trains_in_both_modes(cls, mode):
    from ztlearn.dl.models import Sequential
    B.set_floatx('float32'); B.set_differentiation(mode)
    m = Sequential(init_method = 'he_uniform')
    m.add(Dense(6, input_shape = (4,)))
    m.add(cls(eps = np.float32(1e-5)))
    m.add(Dense(2))
    m.compile(loss = 'mse', optimizer = 'adam')
    rs = np.random.RandomState(1)
    x = rs.randn(16, 4).astype('float32'); y = rs.randn(16, 2).astype('float32')
    first = m.train_on_batch(x, y)[0]
    for _ in range(40):
        last = m.train_on_batch(x, y)[0]
    assert np.isfinite(last) and last < first
