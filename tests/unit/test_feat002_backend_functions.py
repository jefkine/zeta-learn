# -*- coding: utf-8 -*-
"""Unit tests of sin, cos, erf, tril, cumsum, take_along_axis and argsort. Inputs go through the backend and results
are read with B.to_numpy, so the tests do not depend on the active backend. Expected values are hand-calculated."""

import math

import numpy as np
import pytest

from ztlearn import backend as B


def val(x):
    return np.asarray(B.to_numpy(x))


def test_sin_cos_known_values():
    x = B.asarray([0.0, math.pi / 2, math.pi])
    assert np.allclose(val(B.sin(x)), [0.0, 1.0, 0.0], atol = 1e-15)
    assert np.allclose(val(B.cos(x)), [1.0, 0.0, -1.0], atol = 1e-15)


def test_sin_cos_erf_of_python_numbers_are_floats():
    assert (B.sin(0.0), B.cos(0), B.erf(0.0)) == (0.0, 1.0, 0.0)
    assert all(type(r) is float for r in (B.sin(0.0), B.cos(0), B.erf(0.0)))


def test_bool_and_integer_input_give_float64():
    for x in (B.asarray([True, False]), B.asarray([1, 0]), B.asarray(np.array([1, 0], dtype = np.int32))):
        for f in (B.sin, B.cos, B.erf):
            assert B.dtype(f(x)) == 'float64'


def test_float32_is_kept():
    x = B.asarray(np.array([0.5, 1.0], dtype = np.float32))
    for f in (B.sin, B.cos, B.erf):
        assert B.dtype(f(x)) == 'float32'


def test_erf_values_and_symmetry():
    out = val(B.erf(B.asarray([-1.0, 0.5, 0.0, 6.0, -6.0])))
    assert np.allclose(out[:2], [-0.8427007929497149, 0.5204998778130465], atol = 1e-15)
    assert out[2] == 0.0 and out[3] == 1.0 and out[4] == -1.0
    assert val(B.erf(B.asarray([-0.3]))) == -val(B.erf(B.asarray([0.3])))


def test_erf_near_zero_is_linear():
    x = 1e-300
    assert math.isclose(float(val(B.erf(B.asarray([x])))[0]), 2 * x / math.sqrt(math.pi), rel_tol = 1e-12)


def test_tril_diagonals():
    ones = B.ones((3, 3))
    assert np.array_equal(val(B.tril(ones)), [[1, 0, 0], [1, 1, 0], [1, 1, 1]])
    assert np.array_equal(val(B.tril(ones, k = -1)), [[0, 0, 0], [1, 0, 0], [1, 1, 0]])
    assert np.array_equal(val(B.tril(ones, k = 9)), np.ones((3, 3)))
    assert np.array_equal(val(B.tril(ones, k = -5)), np.zeros((3, 3)))


def test_tril_non_square_and_batch_keep_dtype():
    x = B.asarray(np.arange(1, 7).reshape(2, 3))
    assert np.array_equal(val(B.tril(x)), [[1, 0, 0], [4, 5, 0]])
    assert B.dtype(B.tril(x)) == 'int64'
    batch = val(B.tril(B.ones((2, 3, 2, 2))))
    assert batch.shape == (2, 3, 2, 2) and np.all(batch[..., 0, 1] == 0) and np.all(batch[..., 1, 0] == 1)
    assert B.dtype(B.tril(B.asarray([[True, True], [True, True]]))) == 'bool'


def test_tril_does_not_modify_input():
    x = B.ones((2, 2))
    B.tril(x, k = -1)
    assert np.array_equal(val(x), np.ones((2, 2)))


@pytest.mark.parametrize('x', [5.0, [1.0, 2.0], []])
def test_tril_rejects_fewer_than_two_dimensions(x):
    with pytest.raises(ValueError):
        B.tril(x)


def test_cumsum_values_and_dtype():
    x = B.asarray([[1, 2], [3, 4]])
    assert np.array_equal(val(B.cumsum(x, axis = 1)), [[1, 3], [3, 7]])
    assert np.array_equal(val(B.cumsum(x, axis = 0)), [[1, 2], [4, 6]])
    assert np.array_equal(val(B.cumsum(x)), [1, 3, 6, 10])
    assert np.array_equal(val(B.cumsum(x, axis = -1)), [[1, 3], [3, 7]])
    assert B.dtype(B.cumsum(B.asarray(np.array([1, 2], dtype = np.int32)))) == 'int64'
    assert np.array_equal(val(B.cumsum(B.asarray([True, True, False]))), [1, 2, 2])
    assert B.dtype(B.cumsum(B.asarray([True]))) == 'int64'


def test_cumsum_empty_and_bad_axis():
    assert val(B.cumsum(B.zeros((0,)))).shape == (0,)
    with pytest.raises(IndexError):
        B.cumsum(B.ones((2, 2)), axis = 2)


def test_take_along_axis_known_values():
    x = B.asarray([[10, 20, 30], [40, 50, 60]])
    assert np.array_equal(val(B.take_along_axis(x, [[2], [0]], axis = 1)), [[30], [40]])
    assert np.array_equal(val(B.take_along_axis(x, [[-1, -1], [1, 1]], axis = 1)), [[30, 30], [50, 50]])


def test_take_along_axis_broadcasts_both_ways():
    x = B.asarray([[1, 2], [3, 4], [5, 6]])
    # indices with one row against three rows of x
    assert np.array_equal(val(B.take_along_axis(x, [[1, 0]], axis = 1)), [[2, 1], [4, 3], [6, 5]])
    # x with one row against two rows of indices
    one = B.asarray([[7, 8, 9]])
    assert np.array_equal(val(B.take_along_axis(one, [[2], [0]], axis = 1)), [[9], [7]])


def test_take_along_axis_int32_indices_and_dtype():
    x = B.asarray(np.array([[1.5, 2.5]], dtype = np.float32))
    out = B.take_along_axis(x, B.asarray(np.array([[1]], dtype = np.int32)), axis = 1)
    assert B.dtype(out) == 'float32' and val(out)[0, 0] == 2.5


def test_take_along_axis_errors():
    x = B.asarray([[1, 2], [3, 4]])
    with pytest.raises(IndexError):
        B.take_along_axis(x, [[2], [0]], axis = 1)
    with pytest.raises(IndexError):
        B.take_along_axis(x, [[-3], [0]], axis = 1)
    with pytest.raises(ValueError):
        B.take_along_axis(x, [0, 1], axis = 1)
    with pytest.raises(TypeError):
        B.take_along_axis(x, [[0], [0]])


def test_argsort_ties_keep_lower_index_first_in_both_directions():
    assert np.array_equal(val(B.argsort(B.asarray([3, 1, 3, 2]))), [1, 3, 0, 2])
    assert np.array_equal(val(B.argsort(B.asarray([3, 1, 3, 2]), descending = True)), [0, 2, 3, 1])
    assert np.array_equal(val(B.argsort(B.asarray([5, 5, 5]), descending = True)), [0, 1, 2])
    assert np.array_equal(val(B.argsort(B.asarray([True, False, True, False]), descending = True)), [0, 2, 1, 3])


def test_argsort_axes_dtype_and_empty():
    x = B.asarray([[3.0, 1.0], [0.0, 2.0]])
    assert np.array_equal(val(B.argsort(x, axis = 0)), [[1, 0], [0, 1]])
    assert np.array_equal(val(B.argsort(x, axis = 1, descending = True)), [[0, 1], [1, 0]])
    assert B.dtype(B.argsort(x)) == 'int64'
    assert val(B.argsort(B.zeros((2, 0)))).shape == (2, 0)
    with pytest.raises(IndexError):
        B.argsort(x, axis = 2)


def test_tape_gradients_of_the_new_functions(numpy_only):
    from ztlearn import autodiff
    previous = B.get_differentiation()
    B.set_differentiation('auto')
    try:
        _check_tape_gradients(autodiff)
    finally:
        B.set_differentiation(previous)


def _check_tape_gradients(autodiff):
    x = np.array([[0.3, -0.7], [1.1, 0.2]])
    cases = [(B.sin,  np.cos(x)),
             (B.cos,  -np.sin(x)),
             (B.erf,  2 / math.sqrt(math.pi) * np.exp(-x ** 2)),
             (B.tril, np.tril(np.ones((2, 2)))),
             (lambda v: B.cumsum(v, axis = 1), [[2.0, 1.0], [2.0, 1.0]]),
             (lambda v: B.cumsum(v), [[4.0, 3.0], [2.0, 1.0]]),
             (lambda v: B.take_along_axis(v, [[1, 1], [0, 1]], axis = 1), [[0.0, 2.0], [1.0, 1.0]])]
    for f, expected in cases:
        grad = autodiff.gradient(lambda v: B.sum(f(v)))(x)
        assert np.allclose(grad, expected, atol = 1e-12)

