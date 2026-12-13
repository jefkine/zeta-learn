# -*- coding: utf-8 -*-

"""
One test per known bug of the backend refactor spec. Each asserts the behaviour the spec
calls correct.
"""

import numpy as np

import layer_adapter as adapter

from ztlearn import backend as B

from ztlearn.parameter import Parameter
from ztlearn.optimizers import OptimizationFunction, SGDMomentum, NesterovAcceleratedGradient, register_opt
from ztlearn.dl.layers import Dense, Dropout, Conv2D, UpSampling2D, BatchNormalization


def test_bug_optimizer_state_lost():
    # three Adam updates of one weight with a constant gradient g, lr and one optimizer instance.
    # with m and v carried over, m_hat = g and v_hat = g^2 on every step (m = (1 - b1^t) g,
    # v = (1 - b2^t) g^2), so each step moves the weight by lr * g / (g + eps).
    lr, g, eps = 0.1, 0.5, 1e-8
    optimizer  = OptimizationFunction.resolve(register_opt(optimizer_name = 'adam', lr = lr, epsilon = eps, decay_lr = False))
    parameter  = Parameter(np.array([1.0]), 'w')

    for step in (1, 2, 3):
        parameter.grad = np.array([g])
        optimizer.step([parameter], 0)

    expected = 1.0 - 3 * lr * g / (g + eps)

    np.testing.assert_allclose(parameter.value, [expected], rtol = 1e-12, atol = 0)


def test_bug_sgd_momentum_kwarg_ignored():
    assert SGDMomentum(momentum = 0.9).momentum == 0.9
    assert NesterovAcceleratedGradient(momentum = 0.5).momentum == 0.5
    assert SGDMomentum().momentum == 0.1
    assert NesterovAcceleratedGradient().momentum == 0.9


def test_bug_conv2d_input_shape_overwritten():
    per_sample = (2, 5, 5)
    layer      = adapter.build_layer(Conv2D(filters = 3, kernel_size = (3, 3), padding = 'same'), per_sample)
    output     = layer.output_shape

    adapter.forward(layer, np.random.RandomState(0).randn(4, *per_sample))

    assert layer.input_shape  == per_sample
    assert layer.output_shape == output


def test_bug_batchnorm_per_pixel_parameters():
    channels, height, width = 2, 3, 3
    layer = adapter.build_layer(BatchNormalization(), (channels, height, width))

    assert sum(B.size(p.value) for p in layer.parameters()) == 2 * channels


def test_bug_backward_uses_updated_weights():
    # backward only sets gradients, so the returned input gradient uses the weights as they were
    rng   = np.random.RandomState(0)
    layer = adapter.build_layer(Dense(3), (4,), seed = 1)
    grad  = rng.randn(2, 3)

    adapter.forward(layer, rng.randn(2, 4))
    weights_before = B.to_numpy(B.copy(layer.weights.value))

    returned = adapter.backward(layer, grad)

    np.testing.assert_allclose(returned, grad @ weights_before.T, rtol = 1e-12, atol = 1e-12)
    np.testing.assert_array_equal(B.to_numpy(layer.weights.value), weights_before)


def test_bug_dropout_inference_scaling():
    inputs = np.random.RandomState(0).randn(3, 6)
    layer  = adapter.build_layer(Dropout(0.5), (6,))

    output = adapter.forward(layer, inputs, training = False)

    np.testing.assert_array_equal(output, inputs)


def test_bug_upsampling2d_backward_drops_gradient():
    rng   = np.random.RandomState(0)
    layer = adapter.build_layer(UpSampling2D(size = (2, 2)), (2, 3, 3))
    adapter.forward(layer, rng.randn(2, 2, 3, 3))

    grad     = rng.randn(2, 2, 6, 6)
    returned = adapter.backward(layer, grad)

    # each input element feeds a 2 x 2 block of the output; its gradient is the sum over that block
    expected = grad.reshape(2, 2, 3, 2, 3, 2).sum(axis = (3, 5))

    np.testing.assert_allclose(returned, expected, rtol = 1e-12, atol = 1e-12)


def test_bug_initializer_discards_seed():
    weights = []
    for _ in range(2):
        adapter.seed_library_random(1234)
        layer = adapter.build_layer(Dense(3), (4,), initializer = 'he_uniform')
        weights.append(B.to_numpy(B.copy(layer.weights.value)))

    np.testing.assert_array_equal(weights[0], weights[1])
