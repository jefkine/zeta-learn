# -*- coding: utf-8 -*-
"""FEAT-002 AC-04 (tril) and AC-05 (cumsum), on both backends, against plain Python loop references."""

import numpy as np
import pytest

import f2common as common

TRIL_SHAPES = [(3, 3), (4, 4), (3, 5), (5, 3), (1, 1), (2, 3, 5), (2, 3, 4, 4), (0, 3), (3, 0)]
KS          = [-5, -1, 0, 1, 2, 9]


@pytest.mark.parametrize('k', KS)
@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('shape', TRIL_SHAPES)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac04_tril_equals_the_loop_reference(backend_name, shape, dtype, k):
    """AC-04: tril equals a Python-loop reference for the shapes of section 8, k in {-5, -1, 0, 1, 2, 9}, each dtype; dtype and shape kept; the input is not modified."""
    B = common.setup(backend_name)
    x = common.make(dtype, shape, kind = 'positive')
    before = x.copy()
    arg = common.given(backend_name, x)
    out = B.tril(arg, k = k)
    if backend_name == 'torch':
        assert common.is_tensor(out)
    common.assert_same(out, common.ref_tril(x, k), label = 'tril')
    assert np.array_equal(common.to_np(arg), before), 'the input was modified'


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac04_section5_values_and_default_k(backend_name):
    """AC-04 / section 5: tril(ones((3, 3))) and tril(ones((3, 3)), k = -1); k defaults to 0 and may be positional."""
    B = common.setup(backend_name)
    ones = np.ones((3, 3))
    common.assert_same(B.tril(common.given(backend_name, ones)), np.array([[1., 0., 0.], [1., 1., 0.], [1., 1., 1.]]))
    common.assert_same(B.tril(common.given(backend_name, ones), k = -1), np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.]]))
    common.assert_same(B.tril(common.given(backend_name, ones), 1), np.array([[1., 1., 0.], [1., 1., 1.], [1., 1., 1.]]))


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac04_lists_are_accepted(backend_name):
    """AC-04 / 4: a nested list is accepted (ints give int64)."""
    B = common.setup(backend_name)
    common.assert_same(B.tril([[1, 2, 3], [4, 5, 6]]), np.array([[1, 0, 0], [4, 5, 0]], dtype = np.int64))


@pytest.mark.parametrize('shape', [(), (4,), (0,)])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac04_fewer_than_two_dimensions_raises_value_error(backend_name, shape):
    """AC-04 / 9: tril of a 0-d or 1-D array raises ValueError on both backends."""
    B = common.setup(backend_name)
    with pytest.raises(ValueError):
        B.tril(common.given(backend_name, np.ones(shape)))
    with pytest.raises(ValueError):
        B.tril(common.given(backend_name, np.ones(shape)), k = 1)


# ------------------------------------------------------------------ cumsum

CUM_CASES = [((3, 4), None), ((3, 4), 0), ((3, 4), 1), ((3, 4), -1), ((3, 4), -2), ((2, 3, 4), 0), ((2, 3, 4), 1), ((2, 3, 4), 2), ((2, 3, 4), -1),
             ((2, 3, 4), -3), ((2, 3, 4), None), ((6,), 0), ((6,), None), ((6,), -1), ((0,), 0), ((0,), None), ((0, 3), 0), ((0, 3), 1), ((0, 3), None),
             ((3, 0), 0), ((3, 0), 1), ((3, 0), None)]


@pytest.mark.parametrize('shape, axis', CUM_CASES)
@pytest.mark.parametrize('dtype', ['float32', 'float64', 'int32', 'int64', 'bool', 'int8', 'int16'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac05_cumsum_equals_the_loop_reference(backend_name, dtype, shape, axis):
    """AC-05: cumsum equals a Python-loop reference along every axis (negative ones too) and for axis = None (flattened 1-D result); floats keep their dtype, bool and integers give int64; the input is not modified."""
    B = common.setup(backend_name)
    x = common.make('int64', shape, kind = 'positive').astype(dtype) if dtype in ('int8', 'int16') else common.make(dtype, shape)
    before = x.copy()
    arg = common.given(backend_name, x)
    out = B.cumsum(arg, axis = axis)
    if backend_name == 'torch':
        assert common.is_tensor(out)
    ref = common.ref_cumsum(x, axis)
    want_dtype = dtype if dtype.startswith('float') else 'int64'
    assert common.dtype_name(out) == want_dtype, (common.dtype_name(out), want_dtype)
    if dtype.startswith('float'):
        common.assert_close(out, ref, atol = common.tol_for(dtype), rtol = common.tol_for(dtype), label = 'cumsum')
    else:
        common.assert_same(out, ref, label = 'cumsum')
    assert np.array_equal(common.to_np(arg), before), 'the input was modified'


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac05_section5_values_default_axis_and_positional(backend_name):
    """AC-05 / section 5: cumsum([[1, 2], [3, 4]], axis = 1) is [[1, 3], [3, 7]] (int64); cumsum of the same without axis is [1, 3, 6, 10]; axis may be positional."""
    B = common.setup(backend_name)
    common.assert_same(B.cumsum([[1, 2], [3, 4]], axis = 1), np.array([[1, 3], [3, 7]], dtype = np.int64))
    common.assert_same(B.cumsum([[1, 2], [3, 4]]), np.array([1, 3, 6, 10], dtype = np.int64))
    common.assert_same(B.cumsum([[1, 2], [3, 4]], 0), np.array([[1, 2], [4, 6]], dtype = np.int64))


@pytest.mark.parametrize('axis', [2, -3, 5])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac05_axis_out_of_range_raises_index_error(backend_name, axis):
    """AC-05 / 9: an axis out of range raises IndexError on torch and AxisError (an IndexError and a ValueError) on numpy."""
    B = common.setup(backend_name)
    with pytest.raises(IndexError) as info:
        B.cumsum(common.given(backend_name, np.ones((3, 4))), axis = axis)
    if backend_name == 'numpy':
        assert isinstance(info.value, ValueError)
