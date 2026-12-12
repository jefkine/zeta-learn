# -*- coding: utf-8 -*-

"""
One test per known bug of the backend refactor spec. Each asserts the behaviour the spec
calls correct. A test whose bug reproduces carries a strict expected-failure marker, so it
turns into a failure once the bug is fixed and the marker must then be removed.
"""

import numpy as np
import pytest

import layer_adapter as adapter

from ztlearn.optimizers import OptimizationFunction, SGDMomentum, register_opt
from ztlearn.dl.layers import Dense, Dropout, Conv2D, UpSampling2D, BatchNormalization


@pytest.mark.xfail(strict = True, reason = 'KNOWN-BUG: Adam keeps m and v on an optimizer object that the layers discard after every step (optimizers.py:195-199).')
def test_bug_optimizer_state_lost():
    # three Adam updates of one weight with a constant gradient g, lr and a new wrapper per update.
    # with m and v carried over, m_hat = g and v_hat = g^2 on every step (m = (1 - b1^t) g,
    # v = (1 - b2^t) g^2), so each step moves the weight by lr * g / (g + eps).
    lr, g, eps = 0.1, 0.5, 1e-8
    spec       = register_opt(optimizer_name = 'adam', lr = lr, epsilon = eps, decay_lr = False)

    weights = np.array([1.0])
    for step in (1, 2, 3):
        weights = OptimizationFunction(spec).update(weights, np.array([g]), 0, step, 1)

    expected = 1.0 - 3 * lr * g / (g + eps)

    np.testing.assert_allclose(weights, [expected], rtol = 1e-12, atol = 0)


@pytest.mark.xfail(strict = True, reason = 'KNOWN-BUG: SGDMomentum looks up the misspelled keyword momemtum, so the momentum argument is ignored (optimizers.py:134).')
def test_bug_sgd_momentum_kwarg_ignored():
    assert SGDMomentum(momentum = 0.9).momentum == 0.9


@pytest.mark.xfail(strict = True, reason = 'KNOWN-BUG: Conv2D forward overwrites input_shape with the batch shape, which changes output_shape (convolutional.py:114).')
def test_bug_conv2d_input_shape_overwritten():
    per_sample = (2, 5, 5)
    layer      = adapter.build_layer(Conv2D(filters = 3, kernel_size = (3, 3), padding = 'same'), per_sample)
    output     = layer.output_shape

    adapter.forward(layer, np.random.RandomState(0).randn(4, *per_sample))

    assert layer.input_shape  == per_sample
    assert layer.output_shape == output


@pytest.mark.xfail(strict = True, reason = 'KNOWN-BUG: BatchNormalization allocates gamma and beta of the full input shape, one pair per pixel (normalization.py:60-61).')
def test_bug_batchnorm_per_pixel_parameters():
    channels, height, width = 2, 3, 3
    layer = adapter.build_layer(BatchNormalization(), (channels, height, width))

    assert layer.layer_parameters == 2 * channels


@pytest.mark.xfail(strict = True, reason = 'KNOWN-BUG: Dense backward returns grad @ W after the optimizer has updated W in place (core.py:119-131).')
def test_bug_backward_uses_updated_weights():
    rng   = np.random.RandomState(0)
    layer = adapter.build_layer(Dense(3), (4,), lr = 0.5, seed = 1)
    grad  = rng.randn(2, 3)

    adapter.forward(layer, rng.randn(2, 4))
    weights_before = adapter.parameters(layer)['weights'].copy()

    returned = adapter.backward(layer, grad, 2)

    np.testing.assert_allclose(returned, grad @ weights_before.T, rtol = 1e-12, atol = 1e-12)


@pytest.mark.xfail(strict = True, reason = 'KNOWN-BUG: Dropout multiplies its input by the keep probability in inference mode although training already rescales by 1 / keep_prob (core.py:163).')
def test_bug_dropout_inference_scaling():
    inputs = np.random.RandomState(0).randn(3, 6)
    layer  = adapter.build_layer(Dropout(0.5), (6,))

    output = adapter.forward(layer, inputs, train_mode = False)

    np.testing.assert_array_equal(output, inputs)


@pytest.mark.xfail(strict = True, reason = 'KNOWN-BUG: UpSampling2D backward keeps one element per block instead of summing the block (core.py:233).')
def test_bug_upsampling2d_backward_drops_gradient():
    rng   = np.random.RandomState(0)
    layer = adapter.build_layer(UpSampling2D(size = (2, 2)), (2, 3, 3))
    adapter.forward(layer, rng.randn(2, 2, 3, 3))

    grad     = rng.randn(2, 2, 6, 6)
    returned = adapter.backward(layer, grad, 2)

    # each input element feeds a 2 x 2 block of the output; its gradient is the sum over that block
    expected = grad.reshape(2, 2, 3, 2, 3, 2).sum(axis = (3, 5))

    np.testing.assert_allclose(returned, expected, rtol = 1e-12, atol = 1e-12)


@pytest.mark.xfail(strict = True, reason = 'KNOWN-BUG: the initializers call np.random.seed(None) and so discard the seed set by the caller (initializers.py:48, 79, 111, 143).')
def test_bug_initializer_discards_seed():
    weights = []
    for _ in range(2):
        adapter.seed_library_random(1234)
        layer = adapter.build_layer(Dense(3), (4,), initializer = 'he_uniform')
        weights.append(adapter.parameters(layer)['weights'].copy())

    np.testing.assert_array_equal(weights[0], weights[1])
