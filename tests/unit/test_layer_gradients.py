# -*- coding: utf-8 -*-

"""
Finite-difference tests of the gradients of every layer that has a backward pass.

The scalar differentiated is sum(output * R) for a fixed random array R, so the upstream
gradient handed to the backward pass is R and every output element has its own weight.

Exemptions:
  * ConvToeplitzMat has no backward pass (it raises NotImplementedError), so it has no gradient test.
  * Embedding takes integer token indices, so it has parameter-gradient tests only.
  * the abstract Layer and the Conv and Pool base classes are not tested directly.
"""

import numpy as np
import pytest

import layer_adapter as adapter

from ztlearn import backend as B

from gradcheck import numerical_gradient, numerical_parameter_gradient, assert_gradients_close, to_np

from ztlearn.dl.layers import Activation, Dense, Dropout, Flatten, Reshape, UpSampling2D
from ztlearn.dl.layers import MaxPooling2D, AveragePool2D, Conv2D, ConvLoop2D
from ztlearn.dl.layers import BatchNormalization, LayerNormalization1D, Embedding, RNN, GRU, LSTM

DATA_SEED  = 11
PARAM_SEED = 23
DRAW_SEED  = 5  # seeds the dropout draw before every forward pass so that the mask is fixed
VOCAB_SIZE = 5

# name: (factory, per-sample input shape, batch size, scale of the input values)
LAYER_CASES = {
    'Activation'           : (lambda: Activation('tanh'),                                          (4,),      3, 1.0),
    'Dense'                : (lambda: Dense(3),                                                    (4,),      3, 1.0),
    'Dropout'              : (lambda: Dropout(0.5),                                                (6,),      3, 1.0),
    'Flatten'              : (lambda: Flatten(),                                                   (2, 3, 3), 2, 1.0),
    'Reshape'              : (lambda: Reshape((6,)),                                               (2, 3),    3, 1.0),
    'UpSampling2D'         : (lambda: UpSampling2D(size = (2, 2)),                                 (2, 3, 3), 2, 1.0),
    'MaxPooling2D'         : (lambda: MaxPooling2D(pool_size = (2, 2), strides = (1, 1)),          (2, 4, 4), 2, 1.0),
    'AveragePool2D'        : (lambda: AveragePool2D(pool_size = (2, 2), strides = (1, 1)),         (2, 4, 4), 2, 1.0),
    'Conv2D'               : (lambda: Conv2D(filters = 3, kernel_size = (3, 3), padding = 'same'), (2, 5, 5), 2, 1.0),
    'ConvLoop2D'           : (lambda: ConvLoop2D(filters = 2, kernel_size = (3, 3)),               (2, 6, 6), 2, 1.0),
    'BatchNormalization'   : (lambda: BatchNormalization(),                                        (3,),      4, 1.0),
    'LayerNormalization1D' : (lambda: LayerNormalization1D(),                                      (4,),      3, 1.0),
    'RNN'                  : (lambda: RNN(3, activation = 'tanh'),                                 (3, 4),    2, 0.5),
    'GRU'                  : (lambda: GRU(3, activation = 'tanh'),                                 (3, 4),    2, 0.5),
    'LSTM'                 : (lambda: LSTM(3, activation = 'tanh'),                                (3, 4),    2, 0.5),
    'Embedding'            : (lambda: Embedding(VOCAB_SIZE, 3, input_length = 4),                  (4,),      2, 1.0)
}

INPUT_GRADIENT_CASES = [pytest.param(name, id = name) for name in LAYER_CASES if name != 'Embedding']

PARAMETER_CASES = [pytest.param(name, attribute, id = '{}-{}'.format(name, attribute))
                   for name in LAYER_CASES for attribute in adapter.parameter_names(name)]


def make_data(name):
    factory, shape, batch, scale = LAYER_CASES[name]
    rng = np.random.RandomState(DATA_SEED)

    if name == 'Embedding':
        return factory, shape, rng.randint(0, VOCAB_SIZE, size = (batch,) + shape)

    return factory, shape, scale * rng.randn(batch, *shape)


def make_upstream(layer, inputs, name):
    adapter.seed_library_random(DRAW_SEED)
    output = adapter.forward(layer, inputs)
    rng    = np.random.RandomState(DATA_SEED + 1)
    scale  = 0.3 if name in ('RNN', 'GRU', 'LSTM') else 1.0 # keeps recurrent gradients inside the clipping range

    return scale * rng.uniform(-1., 1., output.shape)


@pytest.mark.parametrize('name', INPUT_GRADIENT_CASES)
def test_input_gradient(name):
    factory, shape, inputs = make_data(name)

    layer    = adapter.build_layer(factory(), shape, seed = PARAM_SEED)
    upstream = make_upstream(layer, inputs, name)

    def scalar():
        adapter.seed_library_random(DRAW_SEED)
        return float(np.sum(adapter.forward(layer, inputs) * upstream))

    numeric = numerical_gradient(scalar, inputs)

    adapter.seed_library_random(DRAW_SEED)
    analytic = adapter.input_gradient(layer, inputs, upstream)

    assert_gradients_close(analytic, numeric)


@pytest.mark.parametrize('name, attribute', PARAMETER_CASES)
def test_parameter_gradient(name, attribute):
    factory, shape, inputs = make_data(name)

    layer    = adapter.build_layer(factory(), shape, seed = PARAM_SEED)
    upstream = make_upstream(layer, inputs, name)

    def scalar():
        adapter.seed_library_random(DRAW_SEED)
        return float(np.sum(adapter.forward(layer, inputs) * upstream))

    numeric = numerical_parameter_gradient(scalar, adapter.parameters(layer)[attribute])

    adapter.seed_library_random(DRAW_SEED)
    analytic = adapter.parameter_gradients(layer, inputs, upstream)[attribute]

    assert_gradients_close(analytic, numeric)


PARAMETRIC_CASES = [pytest.param(name, id = name) for name in LAYER_CASES if adapter.parameter_names(name)]


@pytest.mark.parametrize('name', PARAMETRIC_CASES)
def test_backward_leaves_parameter_values_unchanged(name):
    factory, shape, inputs = make_data(name)

    layer    = adapter.build_layer(factory(), shape, seed = PARAM_SEED)
    upstream = make_upstream(layer, inputs, name)
    before   = {attribute: np.array(to_np(parameter.value)) for attribute, parameter in adapter.parameters(layer).items()}

    adapter.input_gradient(layer, inputs, upstream)

    for attribute, parameter in adapter.parameters(layer).items():
        assert parameter.grad is not None
        assert B.shape(parameter.grad) == B.shape(parameter.value)
        np.testing.assert_array_equal(to_np(parameter.value), before[attribute])


@pytest.mark.parametrize('name', PARAMETRIC_CASES)
def test_no_dead_parameter(name):
    factory, shape, inputs = make_data(name)

    layer     = adapter.build_layer(factory(), shape, seed = PARAM_SEED)
    upstream  = make_upstream(layer, inputs, name)
    gradients = adapter.parameter_gradients(layer, inputs, upstream)

    for attribute, gradient in gradients.items():
        assert np.any(gradient != 0), '{} has an identically zero gradient'.format(attribute)


@pytest.mark.parametrize('padding', ['same', 'valid'])
def test_conv_loop_matches_conv2d(padding):
    rng    = np.random.RandomState(DATA_SEED)
    inputs = rng.randn(2, 2, 6, 6)

    fast = adapter.build_layer(Conv2D(filters = 3, kernel_size = (3, 3), padding = padding), (2, 6, 6), seed = PARAM_SEED)
    slow = adapter.build_layer(ConvLoop2D(filters = 3, kernel_size = (3, 3), padding = padding), (2, 6, 6), seed = PARAM_SEED)
    for name in ('weights', 'bias'):
        getattr(slow, name).value = B.reshape(getattr(fast, name).value, B.shape(getattr(slow, name).value))

    out_fast = adapter.forward(fast, inputs)
    out_slow = adapter.forward(slow, inputs)
    np.testing.assert_allclose(out_slow, out_fast, rtol = 0, atol = 1e-10)

    upstream = rng.uniform(-1., 1., out_fast.shape)
    dx_fast  = adapter.backward(fast, upstream)
    dx_slow  = adapter.backward(slow, upstream)

    np.testing.assert_allclose(dx_slow, dx_fast, rtol = 0, atol = 1e-10)
    for name in ('weights', 'bias'):
        np.testing.assert_allclose(to_np(getattr(slow, name).grad), to_np(getattr(fast, name).grad).reshape(B.shape(getattr(slow, name).grad)), rtol = 0, atol = 1e-10)
