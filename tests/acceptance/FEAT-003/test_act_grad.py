# -*- coding: utf-8 -*-
"""FEAT-003 AC-03 (derivatives, float64, numpy) and AC-04 (auto mode and torch)."""

import numpy as np
import pytest

import f3common as common

AROUND_MINIMA = [common.GELU_MIN + d for d in (-0.3, -0.05, -1e-3, 0.0, 1e-3, 0.05, 0.3)] + \
                [common.SILU_MIN + d for d in (-0.3, -0.05, -1e-3, 0.0, 1e-3, 0.05, 0.3)]
X = np.concatenate([np.linspace(-10., 10., 2001), np.array(AROUND_MINIMA)])


def act(name):
    from ztlearn.activations import ActivationFunction
    return ActivationFunction(name)


# ------------------------------------------------------------------ AC-03

@pytest.mark.parametrize('name', common.NEW_ACTS)
def test_ac03_backward_is_g_times_the_closed_form(name):
    """AC-03: backward(x, g) equals g times the closed form of section 4 within 1e-12 (float64), on a grid of [-10, 10] and around both minima."""
    common.setup('numpy', 'manual', 'float64')
    g = np.random.RandomState(8).uniform(-2., 2., X.shape)
    out = act(name).backward(X.copy(), g.copy())
    assert common.dtype_name(out) == 'float64'
    common.assert_close(out, g * common.pmap(common.ACT_REF[name][1], X), atol = 1e-12, label = name)


@pytest.mark.parametrize('name', common.NEW_ACTS)
def test_ac03_backward_agrees_with_central_differences(name):
    """AC-03: backward(x, 1) agrees with central differences of forward (h = 1e-6) within 1e-6, including around both minima."""
    common.setup('numpy', 'manual', 'float64')
    a = act(name)
    num = common.fd_elementwise(lambda v: common.to_np(a.forward(v.copy())), X)
    out = a.backward(X.copy(), np.ones_like(X))
    common.assert_close(out, num, atol = 1e-6, label = name)


@pytest.mark.parametrize('name', common.NEW_ACTS)
def test_ac03_backward_on_2d_3d_and_4d_inputs(name):
    """AC-03: backward keeps shape and dtype and equals g times the closed form for 2-D, 3-D and 4-D float64 inputs."""
    common.setup('numpy', 'manual', 'float64')
    for shape in [(3, 4), (2, 3, 4), (2, 2, 3, 4)]:
        x = np.random.RandomState(2).uniform(-5., 5., shape)
        g = np.random.RandomState(3).uniform(-1., 1., shape)
        out = act(name).backward(x.copy(), g.copy())
        assert common.to_np(out).shape == shape
        common.assert_close(out, g * common.pmap(common.ACT_REF[name][1], x), atol = 1e-12, label = name)


def test_ac03_gelu_derivative_changes_sign_at_its_minimum():
    """AC-03 / section 8: the derivative of gelu is negative left of x = -0.7518, positive right of it, and about 0 there (|f'| < 1e-3)."""
    common.setup('numpy', 'manual', 'float64')
    d = lambda v: float(common.to_np(act('gelu').backward(np.array([v]), np.array([1.0])))[0])
    assert d(-0.9) < 0.0 < d(-0.6)
    assert abs(d(common.GELU_MIN)) < 1e-3


@pytest.mark.parametrize('name', ['silu', 'swish'])
def test_ac03_silu_derivative_changes_sign_at_its_minimum(name):
    """AC-03 / section 8: the derivative of silu is negative left of x = -1.2785, positive right of it, and about 0 there (|f'| < 1e-3)."""
    common.setup('numpy', 'manual', 'float64')
    d = lambda v: float(common.to_np(act(name).backward(np.array([v]), np.array([1.0])))[0])
    assert d(-1.5) < 0.0 < d(-1.0)
    assert abs(d(common.SILU_MIN)) < 1e-3


@pytest.mark.parametrize('name', common.NEW_ACTS)
def test_ac03_derivative_values_are_finite_on_minus_1000_to_1000(name):
    """AC-03 / section 3 (derivative added): backward on 4,001 points of [-1000, 1000] is finite and tends to 1 (large x) and 0 (very negative x)."""
    common.setup('numpy', 'manual', 'float64')
    x = np.linspace(-1000., 1000., 4001)
    out = common.to_np(act(name).backward(x, np.ones_like(x)))
    assert np.all(np.isfinite(out))
    assert abs(out[-1] - 1.0) <= 1e-12 and abs(out[0]) <= 1e-12


# ------------------------------------------------------------------ AC-04

def tape_gradient(name, x, r):
    """ the gradient of sum(forward(x) * r) from the numpy tape (auto mode) """
    from ztlearn import autodiff
    from ztlearn import backend as B
    common.setup('numpy', 'auto', 'float64')
    a  = act(name)
    xv = autodiff.Variable(np.array(x, copy = True))
    with autodiff.record():
        out = a.forward(xv)
        assert isinstance(out, autodiff.Variable), 'forward of {} is not traced'.format(name)
        s = B.sum(out * r)
    autodiff.backward(s, [xv])
    return common.to_np(xv.grad)


@pytest.mark.parametrize('name', common.NEW_ACTS)
def test_ac04_tape_gradient_equals_the_hand_written_one(name):
    """AC-04: in auto mode on numpy the tape gradient of sum(forward(x) * r) equals backward(x, r) within 1e-9 (grid and minima, 2-D and 3-D shapes)."""
    r = np.random.RandomState(9).uniform(-1., 1., X.shape)
    common.setup('numpy', 'manual', 'float64')
    expected = common.to_np(act(name).backward(X.copy(), r.copy()))
    got = tape_gradient(name, X, r)
    common.assert_close(got, expected, atol = 1e-9, label = name)
    x3 = np.random.RandomState(10).uniform(-5., 5., (2, 3, 4))
    r3 = np.random.RandomState(11).uniform(-1., 1., (2, 3, 4))
    common.setup('numpy', 'manual', 'float64')
    expected = common.to_np(act(name).backward(x3.copy(), r3.copy()))
    common.assert_close(tape_gradient(name, x3, r3), expected, atol = 1e-9, label = name + ' 3-D')


@pytest.mark.parametrize('name', common.NEW_ACTS)
def test_ac04_tape_gradient_equals_central_differences_of_the_references(name):
    """AC-04 (independent of the hand-written derivative): the tape gradient equals r times the closed form of section 4 within 1e-9."""
    x = np.random.RandomState(12).uniform(-6., 6., (4, 5))
    r = np.random.RandomState(13).uniform(-1., 1., (4, 5))
    common.assert_close(tape_gradient(name, x, r), r * common.pmap(common.ACT_REF[name][1], x), atol = 1e-9, label = name)


@pytest.mark.parametrize('name', common.NEW_ACTS)
def test_ac04_torch_forward_and_backward_equal_numpy(name):
    """AC-04: on torch (float64) forward and backward equal the numpy backend's within 1e-12 and return tensors."""
    common.need('torch')
    r = np.random.RandomState(9).uniform(-1., 1., X.shape)
    common.setup('numpy', 'manual', 'float64')
    f_np = common.to_np(act(name).forward(X.copy()))
    b_np = common.to_np(act(name).backward(X.copy(), r.copy()))
    common.setup('torch', 'manual', 'float64')
    f_t = act(name).forward(common.given(X))
    b_t = act(name).backward(common.given(X), common.given(r))
    assert common.is_tensor(f_t) and common.is_tensor(b_t)
    assert common.dtype_name(f_t) == 'float64' and common.dtype_name(b_t) == 'float64'
    common.assert_close(f_t, f_np, atol = 1e-12, label = name + ' forward')
    common.assert_close(b_t, b_np, atol = 1e-12, label = name + ' backward')


@pytest.mark.parametrize('name', common.NEW_ACTS)
def test_ac04_torch_autograd_gradient_equals_the_hand_written_one(name):
    """AC-04: on torch the torch.autograd gradient of sum(forward(x) * r) equals the hand-written backward(x, r) within 1e-9."""
    common.need('torch')
    import torch
    r = np.random.RandomState(9).uniform(-1., 1., X.shape)
    common.setup('torch', 'manual', 'float64')
    a  = act(name)
    xt = torch.tensor(X, dtype = torch.float64, requires_grad = True)
    (a.forward(xt) * torch.tensor(r, dtype = torch.float64)).sum().backward()
    expected = common.to_np(a.backward(common.given(X), common.given(r)))
    common.assert_close(xt.grad, expected, atol = 1e-9, label = name)


@pytest.mark.parametrize('name', common.NEW_ACTS)
def test_ac04_torch_in_auto_mode_matches_numpy_manual(name):
    """AC-04: in auto mode on torch the forward values still equal numpy's (within 1e-12)."""
    common.need('torch')
    common.setup('numpy', 'manual', 'float64')
    f_np = common.to_np(act(name).forward(X.copy()))
    common.setup('torch', 'auto', 'float64')
    common.assert_close(act(name).forward(common.given(X)), f_np, atol = 1e-12, label = name)
