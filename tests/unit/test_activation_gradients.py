# -*- coding: utf-8 -*-

"""
Finite-difference test of the backward pass of every registered activation.

The scalar differentiated is sum(activation(x) * R) for a fixed random array R, and R is the
upstream gradient handed to backward. Inputs stay at least 0.05 away from zero, the kink of
relu, leaky_relu, elu and selu.
"""

import numpy as np
import pytest

from gradcheck import numerical_gradient, assert_gradients_close, tensor, to_np

from ztlearn.activations import ActivationFunction

SEED = 3

CASES = [pytest.param(name, id = name) for name in ActivationFunction._functions]


def make_inputs(rng):
    magnitude = rng.uniform(0.05, 2.0, size = (3, 4))
    sign      = rng.choice([-1., 1.], size = (3, 4))

    return magnitude * sign


@pytest.mark.parametrize('name', CASES)
def test_derivative(name):
    rng      = np.random.RandomState(SEED)
    inputs   = make_inputs(rng)
    weights  = rng.uniform(-1., 1., size = inputs.shape)
    function = ActivationFunction(name)

    numeric  = numerical_gradient(lambda: float(np.sum(to_np(function.forward(tensor(inputs))) * weights)), inputs)
    analytic = function.backward(tensor(inputs), tensor(weights))

    assert_gradients_close(analytic, numeric)


def test_softmax_backward_uses_the_jacobian():
    # a one-hot upstream gradient picks one softmax output; its gradient reaches every logit
    inputs   = np.array([[0.2, -0.4, 1.1]])
    grad     = np.array([[1., 0., 0.]])
    function = ActivationFunction('softmax')
    s        = to_np(function.forward(tensor(inputs)))

    expected = s * (grad - np.sum(grad * s, axis = -1, keepdims = True))

    np.testing.assert_allclose(to_np(function.backward(tensor(inputs), tensor(grad))), expected, rtol = 1e-12, atol = 1e-12)
    assert np.all(to_np(function.backward(tensor(inputs), tensor(grad)))[0, 1:] != 0)


def test_softplus_does_not_raise():
    function = ActivationFunction('softplus')
    x        = np.array([[-1., 0.5]])

    np.testing.assert_allclose(to_np(function.backward(tensor(x), tensor(np.ones_like(x)))), 1 / (1 + np.exp(-x)), rtol = 1e-12)
