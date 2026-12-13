# -*- coding: utf-8 -*-

"""Unit tests of the phase 4 backend additions: float32 default, generator, scalar results, in-place family."""

import math
import os
import subprocess
import sys

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.backend import numpy_backend


def test_default_floatx_is_float32_in_a_fresh_process():
    code = "from ztlearn import backend as B; print(B.floatx(), B.zeros((1,)).dtype)"
    env  = dict(os.environ, ZTLEARN_BACKEND = 'numpy')     # the child is about the numpy default, whatever backend this run uses
    out  = subprocess.run([sys.executable, '-c', code], capture_output = True, text = True, check = True, env = env).stdout
    assert out.split() == ['float32', 'float32']


@pytest.mark.parametrize('floatx', ['float32', 'float64'])
def test_creators_and_draws_follow_floatx(floatx):
    B.set_floatx(floatx)
    for x in (B.zeros((2,)), B.ones((2,)), B.empty((2,)), B.full((2,), 1.0), B.eye(2),
              B.normal(size = (3,)), B.uniform(size = (3,)), B.dropout_mask((3,), 0.5)):
        assert B.dtype(x) == floatx
    assert B.dtype(B.normal(size = (3,), dtype = 'float64' if floatx == 'float32' else 'float32')) != floatx


@pytest.mark.parametrize('name, arg, expected', [
    ('sqrt', 4, 2.0), ('exp', 0.0, 1.0), ('log', 1, 0.0), ('square', -3, 9.0), ('abs', -2.5, 2.5),
    ('tanh', 0.0, 0.0), ('sign', -7, -1.0), ('sign', 0.0, 0.0)])
def test_scalar_in_python_float_out(name, arg, expected):
    result = getattr(B, name)(arg)
    assert type(result) is float
    assert result == pytest.approx(expected)


def test_scalar_result_does_not_upcast_float32_array():
    a = B.asarray(np.ones((2, 2), dtype = 'float32'))
    assert B.dtype(B.sqrt(2.0) * a) == 'float32'
    assert B.dtype(B.exp(a)) == 'float32'


def test_seed_reproduces_and_validates():
    B.seed(3)
    a = B.normal(size = (5,)), B.uniform(size = (5,)), B.permutation(9), B.randint(0, 99, size = (4,)), B.dropout_mask((6,), 0.5)
    B.seed(3)
    b = B.normal(size = (5,)), B.uniform(size = (5,)), B.permutation(9), B.randint(0, 99, size = (4,)), B.dropout_mask((6,), 0.5)
    for x, y in zip(a, b):
        assert np.array_equal(x, y)
    for bad in (True, 1.5, '1', [1]):
        with pytest.raises(TypeError):
            B.seed(bad)
    with pytest.raises(ValueError):
        B.seed(-1)
    assert B.seed(0) is None and B.seed(None) is None


def test_global_numpy_stream_is_neither_used_nor_advanced():
    B.seed(1)
    expected = B.normal(size = (4,))
    np.random.seed(0)
    state = np.random.get_state()
    B.seed(1)
    got = B.normal(size = (4,))
    B.uniform(size = (3,)); B.permutation(5); B.randint(0, 3); B.dropout_mask((3,), 0.5)
    B.random_state(None).permutation(4)
    assert np.array_equal(got, expected)
    assert np.array_equal(np.random.get_state()[1], state[1]) and np.random.get_state()[2] == state[2]


def test_random_state_with_seed_is_legacy_and_none_follows_backend_seed():
    assert np.array_equal(B.random_state(3).permutation(12), np.random.RandomState(3).permutation(12))
    B.seed(5); a = B.random_state(None).permutation(12)
    B.seed(5); assert np.array_equal(a, B.random_state(None).permutation(12))


def test_uniform_and_normal_statistics_and_range():
    B.seed(0)
    u = B.uniform(-2.0, 3.0, size = (20000,))
    assert u.min() >= -2.0 and u.max() <= 3.0 and abs(float(u.mean()) - 0.5) < 0.1
    n = B.normal(1.0, 2.0, size = (20000,))
    assert abs(float(n.mean()) - 1.0) < 0.1 and abs(float(n.std()) - 2.0) < 0.1


def test_dropout_mask_values_and_dtype():
    B.set_floatx('float32')
    m = B.dropout_mask((50, 50), 0.8)
    m = B.to_numpy(m)
    assert m.dtype == np.float32
    assert set(np.unique(m).tolist()) <= {0.0, np.float32(1 / 0.8).item()}
    assert abs(float((m > 0).mean()) - 0.8) < 0.05


def test_dropout_mask_makes_no_float64_array_of_the_mask_size():
    B.set_floatx('float32')
    import tracemalloc
    B.dropout_mask((10, 10), 0.5)
    tracemalloc.start()
    B.dropout_mask((1000, 1000), 0.5)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 8 * 1000 * 1000      # a float64 array of the mask size alone would be 8 MB


def test_inplace_group_is_listed_and_documented():
    names = ['iadd', 'isub', 'imul', 'idiv', 'iaddscaled', 'add_into', 'subtract_into', 'multiply_into', 'divide_into',
             'square_into', 'sqrt_into']
    for n in names:
        assert n in numpy_backend.__all__ and callable(getattr(B, n))


def test_inplace_functions_write_and_return():
    x = B.asarray(np.array([1., 2., 3.], dtype = 'float32')); y = B.asarray(np.array([2., 4., 6.], dtype = 'float32'))
    out = B.empty((3,), dtype = 'float32')
    assert B.idiv(x, y) is x and B.tolist(x) == [0.5, 0.5, 0.5]
    x[:] = B.asarray(np.array([1., 2., 3.], dtype = 'float32')); s = B.empty((3,), dtype = 'float32')
    assert B.iaddscaled(x, y, 0.5, s) is x and B.tolist(x) == [2., 4., 6.]
    assert B.tolist(y) == [2., 4., 6.]
    assert B.add_into(out, x, y) is out and B.tolist(out) == [4., 8., 12.]
    assert B.subtract_into(out, x, y) is out and B.tolist(out) == [0., 0., 0.]
    assert B.multiply_into(out, x, y) is out and B.tolist(out) == [4., 16., 36.]
    assert B.divide_into(out, x, y) is out and B.tolist(out) == [1., 1., 1.]
    assert B.square_into(out, y) is out and B.tolist(out) == [4., 16., 36.]
    assert B.sqrt_into(out, out) is out and B.tolist(out) == [2., 4., 6.]
    assert B.dtype(x) == B.dtype(out) == 'float32'
