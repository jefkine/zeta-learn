# -*- coding: utf-8 -*-
"""Verifier gap tests for FEAT-004 (numpy backend)."""
import math
import warnings

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn import autodiff
from ztlearn.objectives import ObjectiveFunction
from ztlearn.dl.layers import Dense
from ztlearn.dl.models import Sequential
from ztlearn.optimizers import register_opt


@pytest.fixture(autouse = True)
def restore():
    B.set_backend('numpy'); B.set_floatx('float64'); B.set_differentiation('manual')
    yield
    B.set_backend('numpy'); B.set_floatx('float32'); B.set_differentiation('manual')


def ref_loss(z, y):
    z = np.asarray(z, dtype = np.float64)
    total = 0.0
    flat_z = z.reshape(-1, z.shape[-1]); flat_y = np.asarray(y).reshape(-1)
    for row, label in zip(flat_z, flat_y):
        m = max(row)
        lse = m + math.log(sum(math.exp(v - m) for v in row))
        total += -(row[int(label)] - lse)
    return total / z.shape[0]


@pytest.mark.parametrize('dtype', ['int8', 'int16', 'int32', 'int64', 'uint8', 'uint16', 'float16', 'float32', 'float64'])
def test_label_dtypes(dtype):
    rng = np.random.RandomState(1)
    z = rng.randn(6, 5); y = rng.randint(0, 5, 6)
    got = float(B.to_numpy(ObjectiveFunction('scce').forward(z, y.astype(dtype))))
    assert abs(got - ref_loss(z, y)) < 1e-12


def test_bool_labels_for_c2():
    z = np.random.RandomState(2).randn(4, 2)
    y = np.array([True, False, True, True])
    got = float(B.to_numpy(ObjectiveFunction('scce').forward(z, y)))
    assert abs(got - ref_loss(z, y.astype(int))) < 1e-12


@pytest.mark.parametrize('shape', [(3, 1, 4), (3, 5, 1), (1, 1, 1), (2, 3, 1)])
def test_3d_degenerate_shapes(shape):
    rng = np.random.RandomState(3)
    z = rng.randn(*shape); y = rng.randint(0, shape[-1], shape[:-1])
    o = ObjectiveFunction('scce')
    assert abs(float(B.to_numpy(o.forward(z, y))) - ref_loss(z, y)) < 1e-12
    g = B.to_numpy(o.backward(z, y))
    assert g.shape == z.shape
    if shape[-1] == 1:
        assert float(B.to_numpy(o.forward(z, y))) == 0.0 and np.all(g == 0)
    assert float(o.accuracy(z, y)) in (0.0, 1.0) or 0 <= float(o.accuracy(z, y)) <= 1


def test_nonwhole_float_label_observation():
    # unspecified by the spec: record what happens (truncation expected)
    z = np.random.RandomState(4).randn(2, 3)
    r = float(B.to_numpy(ObjectiveFunction('scce').forward(z, np.array([1.7, 0.2]))))
    assert r == float(B.to_numpy(ObjectiveFunction('scce').forward(z, np.array([1, 0]))))


def test_error_order_observation():
    z = np.zeros((2, 3))
    with pytest.raises((ValueError, IndexError)) as e:
        ObjectiveFunction('scce').forward(z, np.array([[5, 5]]))
    print('wrong shape and out of range ->', type(e.value).__name__)


@pytest.mark.parametrize('method', ['forward', 'backward', 'accuracy'])
@pytest.mark.parametrize('labels,exc', [([-1, 0], IndexError), ([0, 3], IndexError), ([0, 10 ** 12], IndexError),
                                        ([[0], [1]], ValueError), (0, ValueError)])
def test_errors(method, labels, exc):
    z = np.zeros((2, 3))
    with pytest.raises(exc):
        getattr(ObjectiveFunction('scce'), method)(z, labels)


def test_uint64_huge_label_does_not_wrap_to_valid():
    # uint64 values above int64 max wrap negative on conversion: still must raise
    z = np.zeros((2, 3))
    with pytest.raises(IndexError):
        ObjectiveFunction('scce').forward(z, np.array([2 ** 64 - 1, 0], dtype = np.uint64))


def test_inputs_not_modified():
    z = np.random.RandomState(5).randn(3, 4); y = np.array([0, 1, 2]); z0 = z.copy(); y0 = y.copy()
    o = ObjectiveFunction('scce'); o.forward(z, y); o.backward(z, y); o.accuracy(z, y)
    assert np.array_equal(z, z0) and np.array_equal(y, y0)


@pytest.mark.parametrize('shape', [(4, 5), (2, 3, 5)])
def test_auto_extreme_logits_gradient(shape):
    rng = np.random.RandomState(6)
    z = rng.randn(*shape) * 1000.0
    z = np.clip(z, -1000, 1000)
    y = rng.randint(0, shape[-1], shape[:-1])
    o = ObjectiveFunction('scce')
    manual = B.to_numpy(o.backward(z, y))
    B.set_differentiation('auto')
    xv = autodiff.Variable(z.copy())
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with np.errstate(over = 'raise', invalid = 'raise', divide = 'raise'):
            with autodiff.record([]):
                loss = B.mean(o.forward(xv, y.copy()))
            autodiff.backward(loss, [xv])
    g = B.to_numpy(xv.grad)
    assert np.all(np.isfinite(g))
    # tape gradient of mean(loss) with scalar loss: equals manual
    assert np.max(np.abs(g - manual)) < 1e-9


def test_float32_logits_extreme():
    B.set_floatx('float32')
    z = np.array([[1000., -1000., 0.], [-1000., 1000., 0.]], dtype = np.float32)
    o = ObjectiveFunction('scce')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        l = o.forward(z, [1, 0]); g = o.backward(z, [1, 0])
    assert np.asarray(l).dtype == np.float32 and g.dtype == np.float32
    assert np.isfinite(l) and np.all(np.isfinite(g))
    assert abs(float(l) - 2000.0) < 1e-2 * 2000 * 1e-3 + 1e-3


def _model(loss):
    m = Sequential(init_method = 'he_uniform')
    m.add(Dense(6, activation = 'tanh', input_shape = (4,)))
    m.add(Dense(3))
    m.compile(loss = loss, optimizer = register_opt(optimizer_name = 'sgd', lr = 0.01))
    return m


@pytest.mark.parametrize('loss', ['mse', 'categorical_crossentropy', 'huber'])
def test_existing_objective_still_gets_float_labels(loss, monkeypatch):
    seen = []
    orig = ObjectiveFunction.forward
    def spy(self, p, t, np_type = 'float32'):
        seen.append(B.dtype(t)); return orig(self, p, t, np_type)
    monkeypatch.setattr(ObjectiveFunction, 'forward', spy)
    m = _model(loss)
    x = np.random.RandomState(7).randn(5, 4); y = np.eye(3)[[0, 1, 2, 0, 1]]
    m.test_on_batch(x, y.astype(np.int64))
    assert all(str(d).endswith('float64') for d in seen), seen


def test_recompile_switches_label_dtype():
    m = _model('categorical_crossentropy')
    assert m.objective.label_dtype is None
    m.compile(loss = 'scce', optimizer = register_opt(optimizer_name = 'sgd', lr = 0.01))
    assert m.objective.label_dtype == 'int64'
    x = np.random.RandomState(8).randn(5, 4)
    l, a = m.test_on_batch(x, [0, 1, 2, 0, 1])
    assert type(l) is float and type(a) is float


def test_fit_and_evaluate_with_scce_shuffle_validation_small_last_batch():
    m = _model('scce')
    rng = np.random.RandomState(9)
    x = rng.randn(25, 4); y = rng.randint(0, 3, 25)
    m.fit(x, y, batch_size = 8, epochs = 2, validation_data = (x[:7], y[:7]), shuffle_data = True, verbose = False)
    out = m.evaluate(x, y)
    assert out is not None


def test_unknown_name_lists_new_names():
    with pytest.raises(Exception) as e:
        ObjectiveFunction('nope')
    assert 'scce' in str(e.value) and 'sparse_categorical_crossentropy' in str(e.value)


def test_no_floating_point_warning_all_equal_large_c():
    z = np.zeros((2, 1000)); y = [0, 999]
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        l = float(B.to_numpy(ObjectiveFunction('scce').forward(z, y)))
    assert abs(l - math.log(1000)) < 1e-12
