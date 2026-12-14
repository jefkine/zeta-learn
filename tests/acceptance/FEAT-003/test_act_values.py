# -*- coding: utf-8 -*-
"""FEAT-003 AC-02: activation values. Expected values: math.erf / math.exp loops (f3common)."""

import warnings

import numpy as np
import pytest

import f3common as common

GRID = np.linspace(-10., 10., 2001)


def forward(name, x):
    from ztlearn.activations import ActivationFunction
    return ActivationFunction(name).forward(x)


@pytest.mark.parametrize('name', common.NEW_ACTS)
@pytest.mark.parametrize('dtype', common.DTYPES)
def test_ac02_grid_of_2001_points_and_the_section8_points(name, dtype):
    """AC-02: forward on 2,001 points of [-10, 10] and on the points of section 8 (0, +-1e-8, +-40, +-1000, both minima) against the math references: 1e-12 (float64), 1e-5 (float32)."""
    common.setup('numpy', 'manual', dtype)
    x = np.concatenate([GRID, np.array(common.SECTION8_POINTS)]).astype(dtype)
    out = forward(name, x)
    assert common.dtype_name(out) == dtype
    common.assert_close(out, common.pmap(common.ACT_REF[name][0], x), atol = 1e-12 if dtype == 'float64' else 1e-5, label = name)


@pytest.mark.parametrize('dtype', common.DTYPES)
def test_ac02_swish_is_silu_bit_for_bit(dtype):
    """AC-02 / section 5: 'swish' gives the same values as 'silu'."""
    common.setup('numpy', 'manual', dtype)
    x = np.linspace(-12., 12., 501).astype(dtype)
    assert np.array_equal(common.to_np(forward('swish', x)), common.to_np(forward('silu', x)))


@pytest.mark.parametrize('name, expected', [('gelu',  [-0.15865525393145707, 0.0, 0.8413447460685429]),
                                            ('silu',  [-0.2689414213699951, 0.0, 0.7310585786300049]),
                                            ('swish', [-0.2689414213699951, 0.0, 0.7310585786300049])])
def test_ac02_section5_values(name, expected):
    """AC-02 / section 5: forward on [-1.0, 0.0, 1.0] (float64 array) gives the listed values within 1e-12. (Interpretation: an array, not a list, is given.)"""
    common.setup('numpy', 'manual', 'float64')
    out = forward(name, np.array([-1.0, 0.0, 1.0]))
    common.assert_close(out, np.array(expected), atol = 1e-12, label = name)


@pytest.mark.parametrize('name', common.NEW_ACTS)
@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('shape', [(5, 4), (2, 3, 4), (2, 3, 2, 4), (0, 3), (0,), (3, 0, 2)], ids = ['2d', '3d', '4d', 'empty-2d', 'empty-1d', 'empty-3d'])
def test_ac02_dtype_and_shape_are_kept(name, dtype, shape):
    """AC-02: for 2-D, 3-D, 4-D and empty inputs the result has the input's shape and dtype and the reference values."""
    common.setup('numpy', 'manual', dtype)
    x = np.random.RandomState(4).uniform(-4., 4., shape).astype(dtype)
    out = forward(name, x)
    assert common.dtype_name(out) == dtype
    assert common.to_np(out).shape == shape
    common.assert_close(out, common.pmap(common.ACT_REF[name][0], x), atol = 1e-12 if dtype == 'float64' else 1e-5, label = name)


@pytest.mark.parametrize('name', common.NEW_ACTS)
@pytest.mark.parametrize('dtype', common.DTYPES)
def test_ac02_finite_and_warning_free_on_minus_1000_to_1000(name, dtype):
    """AC-02 / section 3: on 4,001 points of [-1000, 1000] the values are finite and no warning is raised (numpy over, invalid and divide errors are turned into exceptions too)."""
    common.setup('numpy', 'manual', dtype)
    x = np.concatenate([np.linspace(-1000., 1000., 4001), [-1000., -745., -710., -700., 700., 710., 745., 1000.]]).astype(dtype)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with np.errstate(over = 'raise', invalid = 'raise', divide = 'raise'):
            out = common.to_np(forward(name, x))
    assert np.all(np.isfinite(out))
    assert common.dtype_name(out) == dtype
    ref = common.pmap(common.ACT_REF[name][0], x)
    assert np.allclose(out.astype(np.float64), ref, rtol = 0, atol = 1e-12 if dtype == 'float64' else 1e-5)


@pytest.mark.parametrize('name', common.NEW_ACTS)
def test_ac02_the_function_values_at_large_inputs(name):
    """AC-02 / section 8: gelu and silu tend to x for large positive x and to 0 for large negative x (float64: within 1e-12)."""
    common.setup('numpy', 'manual', 'float64')
    out = common.to_np(forward(name, np.array([40.0, 1000.0, -40.0, -1000.0])))
    assert np.allclose(out, [40.0, 1000.0, 0.0, 0.0], rtol = 0, atol = 1e-12)
