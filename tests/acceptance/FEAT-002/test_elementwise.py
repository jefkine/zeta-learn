# -*- coding: utf-8 -*-
"""FEAT-002 AC-02 (sin, cos) and AC-03 (erf), on both backends. Expected values: math.sin, math.cos and the decimal module."""

import math

import numpy as np
import pytest

import f2common as common

GRID = np.linspace(-20., 20., 2001)


def reference(name, values):
    fn = {'sin': math.sin, 'cos': math.cos}[name]
    return np.array([fn(v) for v in np.asarray(values, dtype = np.float64).ravel().tolist()]).reshape(np.shape(values))


@pytest.mark.parametrize('name', ['sin', 'cos'])
@pytest.mark.parametrize('dtype', ['float32', 'float64'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_grid_against_math(backend_name, dtype, name):
    """AC-02: sin and cos on 2,001 points of [-20, 20] against math.sin / math.cos: 1e-15 absolute (float64), 1e-6 (float32)."""
    B = common.setup(backend_name)
    x = GRID.astype(dtype)
    out = getattr(B, name)(common.given(backend_name, x))
    assert common.dtype_name(out) == dtype
    common.assert_close(out, reference(name, x), atol = 1e-15 if dtype == 'float64' else 1e-6, label = name)


@pytest.mark.parametrize('name', ['sin', 'cos'])
@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('shape', [(3, 4), (), (0, 3), (2, 3, 2), (5,)])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_float_rule_and_shapes(backend_name, shape, dtype, name):
    """AC-02: float arrays keep their dtype, integer and bool arrays give float64; the shape is kept (0-d and empty included); values equal math's."""
    B = common.setup(backend_name)
    x = common.make(dtype, shape)
    out = getattr(B, name)(common.given(backend_name, x))
    if backend_name == 'torch':
        assert common.is_tensor(out)
    assert common.dtype_name(out) == common.FLOAT_RULE[dtype]
    assert common.to_np(out).shape == shape
    common.assert_close(out, reference(name, x), atol = 1e-6 if dtype == 'float32' else 1e-15, label = name)


@pytest.mark.parametrize('name', ['sin', 'cos', 'erf'])
@pytest.mark.parametrize('value', [0, 0.0, 1, 2.5, -1.5])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_python_numbers_give_python_floats(backend_name, value, name):
    """AC-02 / AC-03: a Python int or float gives a Python float (type float), with the value of math."""
    B = common.setup(backend_name)
    out = getattr(B, name)(value)
    assert type(out) is float, type(out)
    expected = {'sin': math.sin, 'cos': math.cos, 'erf': math.erf}[name](value)
    assert abs(out - expected) <= 1e-15


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_section5_values_of_sin_cos_erf_at_zero(backend_name):
    """AC-02 / section 5: B.sin(0.0) is 0.0, B.cos(0) is 1.0, B.erf(0.0) is 0.0, each a Python float."""
    B = common.setup(backend_name)
    for out, expected in ((B.sin(0.0), 0.0), (B.cos(0), 1.0), (B.erf(0.0), 0.0)):
        assert type(out) is float and out == expected


@pytest.mark.parametrize('name', ['sin', 'cos', 'erf'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_lists_are_accepted(backend_name, name):
    """AC-02 / 4: nested lists are accepted; a float list gives float64 (as numpy), values equal the references."""
    B = common.setup(backend_name)
    out = getattr(B, name)([[0.5, -1.0], [2.0, 0.0]])
    assert common.dtype_name(out) == 'float64'
    ref = {'sin': math.sin, 'cos': math.cos, 'erf': lambda v: float(common.erf_decimal(v))}[name]
    common.assert_close(out, np.array([[ref(0.5), ref(-1.0)], [ref(2.0), ref(0.0)]]), atol = 1e-15)


# ------------------------------------------------------------------ AC-03 erf

def test_ac03_the_reference_itself_is_right():
    """AC-03 (control of the reference): the decimal reference gives erf(1) = 0.84270079294971486934..., the section 5 values, agrees with
    math.erf to 1e-15 and its two methods (series and continued fraction) agree to 1e-30 where both converge."""
    from decimal import Decimal
    assert abs(common.decimal_diff(common.erf_decimal(1.0), Decimal('0.84270079294971486934122063508260926'))) < 1e-30
    assert abs(float(common.erf_decimal(-1.0)) - -0.8427007929497149) < 1e-16
    assert abs(float(common.erf_decimal(0.5)) - 0.5204998778130465) < 1e-16
    for x in (-6., -3.7, -0.3, 0.001, 0.9, 2.2, 3.0, 4.5, 6.):
        assert abs(float(common.erf_decimal(x)) - math.erf(x)) < 1e-15, x
    for t in (3.5, 4.0, 5.5):
        t = Decimal(t)
        from decimal import localcontext
        with localcontext() as ctx:
            ctx.prec = 100
            gap = common.erf_series(t) + common.erfc_fraction(t) - 1
        assert abs(gap) < Decimal('1e-30'), t


ERF_GRID = [round(-6. + 0.01 * i, 10) for i in range(1201)] + [1e-8, -1e-8, 1.2345678, -2.7182818, 4.4444444, -5.5555555, 0.123456789]


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac03_grid_against_decimal(backend_name, dtype):
    """AC-03: erf on a grid of [-6, 6] (1,208 points) against the 40-digit decimal values: 1e-15 absolute (float64), 1e-6 (float32)."""
    from decimal import Decimal
    B = common.setup(backend_name)
    x = np.array(ERF_GRID, dtype = dtype)
    out = common.to_np(B.erf(common.given(backend_name, x)))
    assert out.dtype.name == dtype and out.shape == x.shape
    tol = 1e-15 if dtype == 'float64' else 1e-6
    worst = max(abs(common.decimal_diff(float(g), common.erf_decimal(float(v)))) for g, v in zip(out.tolist(), x.tolist()))
    assert worst <= tol, 'max abs error {:.3g}'.format(worst)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac03_section5_values(backend_name):
    """AC-03 / section 5: B.erf([-1.0, 0.5]) is [-0.8427007929497149, 0.5204998778130465], float64."""
    B = common.setup(backend_name)
    out = B.erf([-1.0, 0.5])
    assert common.dtype_name(out) == 'float64'
    common.assert_close(out, np.array([-0.8427007929497149, 0.5204998778130465]), atol = 1e-15)


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac03_odd_symmetry_is_exact(backend_name, dtype):
    """AC-03: erf(-x) == -erf(x) bit for bit, on a grid of [0, 8]."""
    B = common.setup(backend_name)
    x = np.linspace(0., 8., 801).astype(dtype)
    pos = common.to_np(B.erf(common.given(backend_name, x)))
    neg = common.to_np(B.erf(common.given(backend_name, -x)))
    assert np.array_equal(neg, -pos)


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac03_limits_and_saturation(backend_name, dtype):
    """AC-03 / section 8: erf(+-inf) is +-1, erf is exactly +-1.0 at +-6 and beyond, erf(0) is 0, erf(+-1e-30) is 2/sqrt(pi)*x within a relative 1e-6."""
    B = common.setup(backend_name)
    x = np.array([-np.inf, -30., -8., -6., 6., 8., 30., np.inf], dtype = dtype)
    assert common.to_np(B.erf(common.given(backend_name, x))).tolist() == [-1., -1., -1., -1., 1., 1., 1., 1.]
    assert common.to_np(B.erf(common.given(backend_name, np.zeros(2, dtype = dtype)))).tolist() == [0., 0.]
    tiny = np.array([1e-30, -1e-30], dtype = dtype)
    out  = common.to_np(B.erf(common.given(backend_name, tiny))).astype(np.float64)
    want = 2. / math.sqrt(math.pi) * np.array([1e-30, -1e-30])
    assert np.allclose(out, want, rtol = 1e-6, atol = 0.0)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac03_tiny_float64_arguments_keep_relative_accuracy(backend_name):
    """AC-03 / section 8: erf(+-1e-300) equals 2/sqrt(pi)*x to a relative 1e-12 (float64). (Interpretation: relative, since erf(x) ~ 2x/sqrt(pi).)"""
    B = common.setup(backend_name)
    out = common.to_np(B.erf(common.given(backend_name, np.array([1e-300, -1e-300]))))
    want = 2. / math.sqrt(math.pi) * np.array([1e-300, -1e-300])
    assert np.allclose(out, want, rtol = 1e-12, atol = 0.0)


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac03_monotone_on_a_sorted_grid(backend_name, dtype):
    """AC-03: erf is non-decreasing on a sorted grid of [-7, 7] (4,001 points)."""
    B = common.setup(backend_name)
    x = np.linspace(-7., 7., 4001).astype(dtype)
    out = common.to_np(B.erf(common.given(backend_name, x)))
    assert np.all(np.diff(out.astype(np.float64)) >= 0.0)


@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('shape', [(3, 4), (), (0, 3), (2, 3, 2)])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac03_float_rule_and_shapes(backend_name, shape, dtype):
    """AC-03: float arrays keep their dtype, integer and bool arrays give float64, shapes kept (0-d and empty included), values within 1e-6 of the decimal reference."""
    from decimal import Decimal
    B = common.setup(backend_name)
    x = common.make(dtype, shape)
    out = B.erf(common.given(backend_name, x))
    if backend_name == 'torch':
        assert common.is_tensor(out)
    assert common.dtype_name(out) == common.FLOAT_RULE[dtype]
    got = common.to_np(out)
    assert got.shape == shape
    for g, v in zip(got.ravel().tolist(), x.ravel().tolist()):
        assert abs(common.decimal_diff(g, common.erf_decimal(float(v)))) <= (1e-6 if dtype == 'float32' else 1e-15)
