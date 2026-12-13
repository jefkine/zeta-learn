# -*- coding: utf-8 -*-
"""Unit tests of the sigmoid form and of derivative_from_output (REFAC-010, slice 1). Backend-neutral."""

import warnings

import numpy as np
import pytest

from gradcheck import tensor, to_np

from ztlearn import backend as B
from ztlearn.activations import ActivationFunction


def reference(x):
    """ sigmoid by 1 / (1 + exp(-x)) in float64 numpy, for |x| small enough not to overflow """
    return 1. / (1. + np.exp(-np.asarray(x, dtype = np.float64)))


def test_values_match_the_textbook_formula():
    x = np.linspace(-30., 30., 601)
    assert np.allclose(to_np(ActivationFunction('sigmoid').forward(tensor(x))), reference(x), rtol = 1e-14, atol = 0.)


def test_exactly_one_half_at_zero_and_symmetry():
    x   = np.linspace(-20., 20., 401)
    out = to_np(ActivationFunction('sigmoid').forward(tensor(x)))
    assert out[200] == 0.5
    assert np.allclose(out + out[::-1], 1., atol = 1e-15)


def test_extreme_inputs_give_no_floating_point_warning_and_stay_in_range():
    x = np.array([-1e4, -750., -40., -1e-300, 0., 1e-300, 40., 750., 1e4])
    with warnings.catch_warnings(), np.errstate(all = 'raise', under = 'ignore'):
        warnings.simplefilter('error')
        out = to_np(ActivationFunction('sigmoid').forward(tensor(x)))
    assert np.all(np.isfinite(out)) and np.all(out >= 0.) and np.all(out <= 1.)
    assert out[0] == 0. and out[-1] == 1. and out[4] == 0.5


@pytest.mark.parametrize('floatx', ['float32', 'float64'])
def test_dtype_and_shape_are_kept(floatx):
    B.set_floatx(floatx)
    for shape in [(), (0,), (3,), (2, 4)]:
        out = ActivationFunction('sigmoid').forward(tensor(np.zeros(shape), floatx))
        assert tuple(out.shape) == shape and B.dtype(out) == floatx


def test_backward_is_grad_times_s_times_one_minus_s():
    rng  = np.random.RandomState(0)
    x, g = rng.randn(5, 6) * 4, rng.randn(5, 6)
    s    = reference(x)
    got  = to_np(ActivationFunction('sigmoid').backward(tensor(x), tensor(g)))
    assert np.allclose(got, g * s * (1 - s), rtol = 1e-13, atol = 1e-16)


@pytest.mark.parametrize('name', ['sigmoid', 'tanh'])
def test_derivative_from_output_equals_derivative(name):
    x          = tensor(np.random.RandomState(1).randn(4, 7) * 3)
    activation = ActivationFunction(name)
    out        = activation.forward(x)
    got        = to_np(activation.derivative_from_output(out))
    want       = to_np(activation.activation_func.derivative(x))
    assert np.allclose(got, want, rtol = 1e-14, atol = 1e-16)


def test_derivative_from_output_with_grad_equals_backward():
    rng        = np.random.RandomState(2)
    x, g       = tensor(rng.randn(3, 5)), tensor(rng.randn(3, 5))
    for name in ['sigmoid', 'tanh']:
        activation = ActivationFunction(name)
        got        = to_np(activation.derivative_from_output(activation.forward(x), g))
        assert np.allclose(got, to_np(activation.backward(x, g)), rtol = 1e-14, atol = 1e-16)


def test_derivative_from_output_is_refused_where_not_defined():
    with pytest.raises(NotImplementedError):
        ActivationFunction('relu').derivative_from_output(tensor(np.ones(3)))
