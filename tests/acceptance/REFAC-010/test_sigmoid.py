# -*- coding: utf-8 -*-
"""REFAC-010 AC-01 and AC-02: the sigmoid. The expected values are the old formula exp(-logaddexp(0, -x)) evaluated by the
test in numpy float64 (spec 4.1), and g * s * (1 - s) for the backward pass."""

import decimal

import numpy as np
import pytest

import r10common as common


def old(x):
    return np.exp(-np.logaddexp(0., -np.asarray(x, dtype = np.float64)))


def sigmoid():
    from ztlearn.activations import ActivationFunction
    return ActivationFunction('sigmoid')


def exact_sigmoid(v):
    """ the exact sigmoid of one float, 1 / (1 + exp(-v)), in 60-digit decimal arithmetic """
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        return 1 / (1 + (-decimal.Decimal(float(v))).exp())


def assert_agrees(got, x, label = ''):
    """ within 1e-15 absolute of the old formula everywhere, and within 4e-16 relative of the EXACT value (50+ digit decimal
    arithmetic) for x in [-700, 700]; beyond that exp under/overflows, so only the absolute clause applies """
    got  = np.asarray(got, dtype = np.float64)
    want = old(x)
    x    = np.asarray(x, dtype = np.float64)
    diff = np.abs(got - want)
    assert got.shape == want.shape, label
    assert np.all(diff <= 1e-15), '{} max abs diff {:.3g}'.format(label, float(diff.max()) if diff.size else 0.)
    xs, gs = x.reshape(-1), got.reshape(-1)
    idx = np.nonzero(np.abs(xs) <= 700)[0]
    if idx.size > 3000:
        idx = idx[np.linspace(0, idx.size - 1, 3000).astype(int)]
    worst = 0.
    for i in idx:
        ex = exact_sigmoid(xs[i])
        with decimal.localcontext() as ctx:
            ctx.prec = 60
            rel = float(abs(decimal.Decimal(float(gs[i])) - ex) / ex)
        worst = max(worst, rel)
    assert worst <= 4e-16, '{} max rel diff from the exact value {:.3g}'.format(label, worst)


def random_arrays():
    rng = np.random.RandomState(2024)
    return [rng.uniform(-40, 40, (50, 40)), 10 * rng.randn(1000), 300 * rng.randn(7, 11), rng.uniform(-1e-3, 1e-3, 500)]


def test_ac01_agrees_with_the_old_formula_on_a_grid(f64):
    """AC-01: grid from -750 to 750, float64: within 1e-15 absolute of the old formula and 4e-16 relative of the exact value (|x| <= 700)."""
    x = np.linspace(-750., 750., 30001)
    assert_agrees(sigmoid().forward(x), x, 'grid')


def test_ac01_agrees_with_the_old_formula_on_random_arrays(f64):
    """AC-01: random arrays of several scales and shapes agree with the old formula."""
    for i, x in enumerate(random_arrays()):
        assert_agrees(sigmoid().forward(x), x, 'random {}'.format(i))


def test_ac01_exactly_one_half_at_zero(f64):
    """AC-01: sigmoid(0) is exactly 0.5, alone and inside an array."""
    out = sigmoid().forward(np.array([-1., 0., 1.]))
    assert out[1] == 0.5
    assert float(sigmoid().forward(np.array(0.))) == 0.5


def test_ac01_values_lie_in_the_unit_interval(f64):
    """AC-01: every value is in [0, 1]."""
    x   = np.concatenate([np.linspace(-750., 750., 30001), np.linspace(-1e4, 1e4, 20001)])
    out = np.asarray(sigmoid().forward(x))
    assert np.all(out >= 0.) and np.all(out <= 1.)


def test_ac01_non_decreasing_on_a_sorted_grid(f64):
    """AC-01: non-decreasing on a sorted grid of 10,001 points from -40 to 40."""
    x   = np.linspace(-40., 40., 10001)
    out = np.asarray(sigmoid().forward(x))
    assert out.shape == (10001,)
    assert np.all(np.diff(out) >= 0.)


EDGE_INPUTS = {
    'zero'      : np.array([0.]),
    'tiny'      : np.array([1e-300, -1e-300, 1e-20, -1e-20, 1e-12, -1e-12]),
    'forty'     : np.array([40., -40.]),
    'seven_fifty': np.array([750., -750.]),
    'big'       : np.array([1e4, -1e4]),
    'mixed'     : np.array([[-1e4, -750., -40., -1e-9, 0., 1e-9, 40., 750., 1e4], [3., -3., 0.5, -0.5, 700., -700., 710., -710., 1.]]),
}


@pytest.mark.parametrize('name', sorted(EDGE_INPUTS))
def test_ac02_edge_inputs_give_no_warning(f64, name):
    """AC-02: with numpy's error state set to raise (divide, overflow, invalid) the edge inputs of section 8 give no warning, and the
    values are those of the old formula."""
    x = EDGE_INPUTS[name]
    with np.errstate(divide = 'raise', over = 'raise', invalid = 'raise'):
        out = sigmoid().forward(x)
        back = sigmoid().backward(x, np.ones_like(x))
    assert_agrees(out, x, name)
    assert np.all(np.isfinite(np.asarray(back)))


def test_ac02_whole_range_gives_no_warning(f64):
    """AC-02: inputs from -1e4 to 1e4 give no warning with the error state set to raise."""
    x = np.linspace(-1e4, 1e4, 40001)
    with np.errstate(divide = 'raise', over = 'raise', invalid = 'raise'):
        out = sigmoid().forward(x)
    assert_agrees(out, x, 'range')


def test_ac02_whole_range_gives_no_python_warning(f64):
    """AC-02 / spec 3 (warnings): no Python warning at all (the benchmark runs under -W error::RuntimeWarning)."""
    import warnings
    x = np.concatenate([np.linspace(-1e4, 1e4, 40001), [750., -750., 0., 1e-300]])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        sigmoid().forward(x)
        sigmoid().backward(x, np.ones_like(x))


def test_ac02_float32_in_float32_out():
    """AC-02: float32 input gives float32 output, shape kept, values within float32 rounding of the exact value."""
    x   = np.linspace(-30., 30., 601).astype(np.float32)
    out = sigmoid().forward(x)
    assert np.asarray(out).dtype == np.float32 and np.asarray(out).shape == x.shape
    assert np.allclose(out, old(x.astype(np.float64)), rtol = 1e-6, atol = 1e-7)
    out2 = sigmoid().forward(np.array([[-100., 0., 100.]], dtype = np.float32))
    assert np.asarray(out2).dtype == np.float32 and np.asarray(out2).shape == (1, 3)
    assert out2[0, 1] == np.float32(0.5)


def test_ac02_float64_stays_float64(f64):
    """AC-02: float64 in, float64 out."""
    assert np.asarray(sigmoid().forward(np.array([0.3, -2.]))).dtype == np.float64


@pytest.mark.parametrize('shape', [(), (0,), (0, 3), (1,), (4,), (2, 3), (2, 3, 4)])
def test_ac02_shapes_are_kept(f64, shape):
    """AC-02: the output has the shape of the input, including 0-d and empty."""
    x   = np.random.RandomState(1).uniform(-5, 5, shape)
    out = sigmoid().forward(x)
    assert np.shape(out) == shape
    assert np.asarray(out).dtype == np.float64
    assert_agrees(out, x, 'shape {}'.format(shape))


def test_ac02_python_float(f64):
    """AC-02: a Python float gives the value for that number."""
    for v in (0.0, 1.5, -2.25, 40.0, -750.0):
        assert float(sigmoid().forward(v)) == pytest.approx(float(old(v)), abs = 1e-15)
    assert float(sigmoid().forward(0.0)) == 0.5


def test_ac02_backward_is_g_s_one_minus_s(f64):
    """AC-02: backward(x, g) equals g * s * (1 - s) within 1e-15 absolute (s from the old formula)."""
    rng = np.random.RandomState(5)
    for x in random_arrays()[:3] + [np.linspace(-750., 750., 3001)]:
        g    = rng.randn(*x.shape)
        s    = old(x)
        want = g * s * (1. - s)
        got  = np.asarray(sigmoid().backward(x, g))
        assert got.shape == x.shape
        assert np.all(np.abs(got - want) <= 1e-15)


def test_ac02_backward_keeps_float32():
    """AC-02: backward on float32 input and gradient gives float32."""
    x = np.linspace(-5, 5, 11).astype(np.float32)
    assert np.asarray(sigmoid().backward(x, np.ones_like(x))).dtype == np.float32


# ------------------------------------------------------------------ torch

def torch_values():
    rng = np.random.RandomState(8)
    return np.concatenate([np.linspace(-750., 750., 3001), rng.uniform(-40, 40, 500), [0., 1e4, -1e4, 40., -40.]])


def test_ac02_torch_values_tensors_and_backward():
    """AC-02: on torch the same values within 1e-12, results are tensors, backward equals g*s*(1-s) within 1e-12."""
    import torch
    with common.using('torch', 'float64') as B:
        x = torch_values()
        g = np.random.RandomState(9).randn(*x.shape)
        out  = sigmoid().forward(torch.from_numpy(x.copy()))
        back = sigmoid().backward(torch.from_numpy(x.copy()), torch.from_numpy(g.copy()))
        assert isinstance(out, torch.Tensor) and isinstance(back, torch.Tensor)
        assert out.dtype == torch.float64
        s = old(x)
        assert np.all(np.abs(common.to_np(out) - s) <= 1e-12)
        assert np.all(np.abs(common.to_np(back) - g * s * (1. - s)) <= 1e-12)


def test_ac02_torch_shapes_and_float32():
    """AC-02: on torch 0-d and empty inputs keep their shape; float32 stays float32; 0 gives 0.5."""
    import torch
    with common.using('torch', 'float32'):
        for shape in [(), (0,), (2, 3)]:
            out = sigmoid().forward(torch.zeros(shape, dtype = torch.float32))
            assert isinstance(out, torch.Tensor) and tuple(out.shape) == shape and out.dtype == torch.float32
            if out.numel():
                assert float(out.reshape(-1)[0]) == 0.5


def test_ac02_torch_autograd_agrees_with_backward():
    """AC-02: torch.autograd through forward agrees with backward within 1e-12 (traced with existing backend functions only)."""
    import torch
    with common.using('torch', 'float64'):
        x = torch.tensor(np.linspace(-40., 40., 801), dtype = torch.float64, requires_grad = True)
        g = torch.tensor(np.random.RandomState(4).randn(801), dtype = torch.float64)
        y = sigmoid().forward(x)
        y.backward(g)
        want = sigmoid().backward(x.detach().clone(), g)
        assert x.grad is not None
        assert np.all(np.abs(common.to_np(x.grad) - common.to_np(want)) <= 1e-12)


def test_ac02_torch_no_warning_over_the_range():
    """AC-02: no Python warning on torch for inputs from -1e4 to 1e4."""
    import warnings
    import torch
    with common.using('torch', 'float64'):
        x = torch.tensor(np.linspace(-1e4, 1e4, 20001), dtype = torch.float64)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            out = sigmoid().forward(x)
        assert bool(torch.all(torch.isfinite(out)))
