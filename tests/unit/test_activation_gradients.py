# -*- coding: utf-8 -*-

"""
Finite-difference test of the derivative of every registered activation.

The scalar differentiated is sum(activation(x) * R) for a fixed random array R, so the
expected gradient is R times the derivative the activation reports. Inputs stay at least
0.05 away from zero, the kink of relu, leaky_relu, elu and selu.
"""

import numpy as np
import pytest

from gradcheck import numerical_gradient, assert_gradients_close

from ztlearn.activations import ActivationFunction

SEED = 3

XFAIL = {
    'softmax'    : 'UNLISTED: Softmax.derivative returns the diagonal s * (1 - s) of the Jacobian, not the gradient of the softmax output (activations.py:381-383).',
    'softplus'   : 'UNLISTED: SoftPlus.derivative calls Sigmoid() without its required argument and raises TypeError (activations.py:322).',
    'linear'     : 'UNLISTED: Linear.derivative returns np.eye(rows, cols) where an array of ones is expected (activations.py:541).',
    'identity'   : 'UNLISTED: Linear.derivative returns np.eye(rows, cols) where an array of ones is expected (activations.py:541).'
}

CASES = [pytest.param(name, id = name,
                      marks = [pytest.mark.xfail(strict = True, reason = XFAIL[name])] if name in XFAIL else [])
         for name in ActivationFunction._functions]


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

    numeric  = numerical_gradient(lambda: float(np.sum(function.forward(inputs) * weights)), inputs)
    analytic = weights * function.backward(inputs)

    assert_gradients_close(analytic, numeric)
