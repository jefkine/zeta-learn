# -*- coding: utf-8 -*-
"""FEAT-002 AC-06 (take_along_axis) and AC-07 (argsort), on both backends, against plain Python loop references."""

import numpy as np
import pytest

import f2common as common

TAKE_CASES = [
    # id, x shape, indices, axis
    ('section5-like', (2, 3), [[2], [0]], 1),
    ('full-rows', (2, 3), [[2, 0, 1], [1, 1, 0]], 1),
    ('axis0', (4, 3), [[3, 0, 1], [2, 2, 0]], 0),
    ('neg-axis', (4, 3), [[0], [1], [2], [0]], -1),
    ('repeated', (2, 3), [[1, 1, 1, 1], [2, 2, 0, 2]], 1),
    ('negative-indices', (3, 4), [[-1, -4], [0, -2], [3, -3]], 1),
    ('broadcast-x', (1, 3), [[0, 2], [1, 1], [2, 0], [0, 0]], 1),
    ('broadcast-indices', (4, 3), [[2, 0]], 1),
    ('3d-last', (2, 3, 4), [[[3], [0], [1]], [[2], [2], [0]]], 2),
    ('3d-middle-broadcast', (2, 3, 4), [[[0, 2, 1, 1]], [[2, 2, 0, 1]]], 1),
    ('3d-first-broadcast', (2, 3, 4), [[[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]]], 0),
    ('4d', (2, 2, 3, 3), [[[[0, 1], [2, 2], [1, 0]], [[1, 1], [0, 2], [2, 1]]]], 3),
    ('single-column-x', (3, 1), [[0, 0], [0, 0], [0, -1]], 1),
    ('empty', (0, 3), np.zeros((0, 2), dtype = np.int64).tolist(), 1),
]


@pytest.mark.parametrize('cid, shape, indices, axis', TAKE_CASES, ids = [c[0] for c in TAKE_CASES])
@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_take_along_axis_equals_the_loop_reference(backend_name, dtype, cid, shape, indices, axis):
    """AC-06: take_along_axis equals a Python-loop reference for repeated, negative and broadcast indices, 2-D to 4-D, empty; the result has the dtype of x; inputs are not modified."""
    B = common.setup(backend_name)
    x   = common.make(dtype, shape, kind = 'positive')
    ix  = np.array(indices, dtype = np.int64).reshape(np.array(indices).shape if len(indices) else (0, 2))
    xb, ib = x.copy(), ix.copy()
    arg_x, arg_i = common.given(backend_name, x), common.given(backend_name, ix)
    out = B.take_along_axis(arg_x, arg_i, axis = axis)
    if backend_name == 'torch':
        assert common.is_tensor(out)
    common.assert_same(out, common.ref_take_along_axis(x, ix, axis), label = cid)
    assert np.array_equal(common.to_np(arg_x), xb) and np.array_equal(common.to_np(arg_i), ib)


@pytest.mark.parametrize('index_form', ['int32', 'list', 'numpy-int64'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_index_forms(backend_name, index_form):
    """AC-06 / 8: indices given as int32, as a list and as a numpy array are accepted (also on torch); positional axis; the section 5 values [[30], [40]]."""
    B = common.setup(backend_name)
    x  = [[10, 20, 30], [40, 50, 60]]
    ix = {'int32': np.array([[2], [0]], dtype = np.int32), 'list': [[2], [0]], 'numpy-int64': np.array([[2], [0]])}[index_form]
    if index_form == 'int32':
        ix = common.given(backend_name, ix)
    common.assert_same(B.take_along_axis(x, ix, 1), np.array([[30], [40]], dtype = np.int64))
    common.assert_same(B.take_along_axis(common.given(backend_name, np.array(x)), ix, axis = 1), np.array([[30], [40]], dtype = np.int64))


@pytest.mark.parametrize('indices', [[[3], [0]], [[-4], [0]], [[0], [3]], [[0], [-4]]])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_index_out_of_range_raises_index_error(backend_name, indices):
    """AC-06 / 9: an index outside [-n, n - 1] raises IndexError on both backends (n = 3 here)."""
    B = common.setup(backend_name)
    with pytest.raises(IndexError):
        B.take_along_axis(common.given(backend_name, np.arange(6.).reshape(2, 3)), np.array(indices), axis = 1)


@pytest.mark.parametrize('indices_shape', [(2,), (2, 1, 1), ()])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_indices_with_a_different_number_of_dimensions_raise_value_error(backend_name, indices_shape):
    """AC-06 / 9: indices whose number of dimensions differs from x's raise ValueError on both backends."""
    B = common.setup(backend_name)
    with pytest.raises(ValueError):
        B.take_along_axis(common.given(backend_name, np.arange(6.).reshape(2, 3)), np.zeros(indices_shape, dtype = np.int64), axis = 1)


@pytest.mark.parametrize('axis', [2, -3])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_axis_out_of_range_raises_index_error(backend_name, axis):
    """AC-06 / 9: an axis out of range raises IndexError (AxisError on numpy, which is also a ValueError)."""
    B = common.setup(backend_name)
    with pytest.raises(IndexError):
        B.take_along_axis(common.given(backend_name, np.arange(6.).reshape(2, 3)), np.zeros((2, 1), dtype = np.int64), axis = axis)


# ------------------------------------------------------------------ argsort

ARG_SHAPES = [(1,), (7,), (3, 4), (3, 4, 5), (3, 0), (0, 3), (0,)]


@pytest.mark.parametrize('descending', [False, True])
@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('shape', ARG_SHAPES)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac07_argsort_equals_the_stable_loop_reference_on_every_axis(backend_name, shape, dtype, descending):
    """AC-07: argsort equals the stable Python reference (lower index first among equals, in both directions) on each axis, for each dtype; int64 result of the shape of x; input not modified."""
    B = common.setup(backend_name)
    x = common.make(dtype, shape)
    for axis in range(-len(shape), len(shape)):
        before = x.copy()
        arg = common.given(backend_name, x)
        out = B.argsort(arg, axis = axis, descending = descending)
        if backend_name == 'torch':
            assert common.is_tensor(out)
        common.assert_same(out, common.ref_argsort(x, axis, descending), label = 'axis {}'.format(axis))
        assert np.array_equal(common.to_np(arg), before)


@pytest.mark.parametrize('descending', [False, True])
@pytest.mark.parametrize('dtype', ['float32', 'float64', 'int64', 'bool'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac07_properties_on_long_lanes_with_many_ties(backend_name, dtype, descending):
    """AC-07: on 300-element lanes with many ties the result is int64, a permutation of the lane, sorts the values (non-decreasing, or non-increasing when descending) and the indices increase among equal values."""
    B = common.setup(backend_name)
    rng = np.random.RandomState(5)
    x = np.asarray(rng.randint(0, 4, size = (3, 300)), dtype = dtype) if dtype != 'bool' else rng.rand(3, 300) > 0.5
    out = common.to_np(B.argsort(common.given(backend_name, x), axis = 1, descending = descending))
    assert out.dtype == np.int64 and out.shape == x.shape
    for row, order in zip(x.tolist(), out.tolist()):
        assert sorted(order) == list(range(300))
        values = [row[i] for i in order]
        for a, b, ia, ib in zip(values, values[1:], order, order[1:]):
            assert (a >= b) if descending else (a <= b)
            if a == b:
                assert ia < ib


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac07_section5_values_and_special_inputs(backend_name):
    """AC-07 / section 5: argsort([3, 1, 3, 2]) is [1, 3, 0, 2]; descending gives [0, 2, 3, 1]; all equal gives 0..n-1 in both directions; sorted and reverse sorted inputs."""
    B = common.setup(backend_name)
    i64 = lambda v: np.array(v, dtype = np.int64)
    common.assert_same(B.argsort([3, 1, 3, 2]), i64([1, 3, 0, 2]))
    common.assert_same(B.argsort([3, 1, 3, 2], descending = True), i64([0, 2, 3, 1]))
    common.assert_same(B.argsort([3, 1, 3, 2], -1, True), i64([0, 2, 3, 1]))
    for descending in (False, True):
        common.assert_same(B.argsort(common.given(backend_name, np.full(6, 2.5)), descending = descending), i64(range(6)))
        common.assert_same(B.argsort(common.given(backend_name, np.zeros(5, dtype = bool)), descending = descending), i64(range(5)))
    common.assert_same(B.argsort(common.given(backend_name, np.arange(5.))), i64([0, 1, 2, 3, 4]))
    common.assert_same(B.argsort(common.given(backend_name, np.arange(5.)), descending = True), i64([4, 3, 2, 1, 0]))
    common.assert_same(B.argsort(common.given(backend_name, np.arange(5.)[::-1].copy())), i64([4, 3, 2, 1, 0]))
    common.assert_same(B.argsort(common.given(backend_name, np.arange(5.)[::-1].copy()), descending = True), i64([0, 1, 2, 3, 4]))
    common.assert_same(B.argsort([[2, 1], [1, 2]], axis = 0), i64([[1, 0], [0, 1]]))


@pytest.mark.parametrize('axis', [1, -2])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac07_axis_out_of_range_raises_index_error(backend_name, axis):
    """AC-07 / 9: an axis out of range raises IndexError (AxisError on numpy, which is also a ValueError)."""
    B = common.setup(backend_name)
    with pytest.raises(IndexError):
        B.argsort(common.given(backend_name, np.arange(4.)), axis = axis)
