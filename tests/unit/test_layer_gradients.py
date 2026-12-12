# -*- coding: utf-8 -*-

"""
Finite-difference tests of the gradients of every layer that has a backward pass.

The scalar differentiated is sum(output * R) for a fixed random array R, so the upstream
gradient handed to the backward pass is R and every output element has its own weight.

Exemptions:
  * ConvToeplitzMat has no backward pass, so it has no gradient test.
  * Embedding takes integer token indices, so it has parameter-gradient tests only.
  * the abstract Layer and the Conv and Pool base classes are not tested directly.
"""

import numpy as np
import pytest

import layer_adapter as adapter

from gradcheck import numerical_gradient, assert_gradients_close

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

# Strict expected failures. Each entry was run and seen to fail; the library line behind it is
# given in KNOWN_FAILURES.md. KNOWN-BUG is one of the eight bugs of the refactor spec, UNLISTED
# is any other library defect.
CONVLOOP_FORWARD = 'UNLISTED: ConvLoop2D forward assigns a (1,) bias slice to a scalar output element, which numpy 2.5 rejects (convolutional.py:232).'
RECURRENT_BACKWARD = {
    'RNN'  : 'UNLISTED: RNN input gradient keeps only the local term of each step and drops the path through the recurrent state (rnn.py:127).',
    'GRU'  : 'UNLISTED: GRU forward feeds the gates a hidden state that is always zero and backward applies activation derivatives to activated values (gru.py:126, 188-202).',
    'LSTM' : 'UNLISTED: LSTM forward feeds the gates a hidden state that is always zero and backward applies gate derivatives to activated values (lstm.py:141, 197-214).'
}

INPUT_XFAIL = {
    'UpSampling2D'         : 'KNOWN-BUG: UpSampling2D backward keeps one gradient element per block and drops the rest (core.py:233).',
    'ConvLoop2D'           : CONVLOOP_FORWARD,
    'LayerNormalization1D' : 'UNLISTED: LayerNormalization1D backward uses batch-axis statistics although forward normalizes over the last axis (normalization.py:174).',
    'RNN'                  : RECURRENT_BACKWARD['RNN'],
    'GRU'                  : RECURRENT_BACKWARD['GRU'],
    'LSTM'                 : RECURRENT_BACKWARD['LSTM']
}

PARAMETER_XFAIL = {
    'ConvLoop2D-weights'  : CONVLOOP_FORWARD,
    'ConvLoop2D-bias'     : CONVLOOP_FORWARD,
    'Embedding-weights'   : 'UNLISTED: Embedding backward builds a (batch, input_dim) weight gradient instead of (input_dim, output_dim) (embedding.py:87).'
}
for _attribute in ('W_update', 'W_reset', 'W_cell', 'b_update', 'b_reset', 'b_cell'):
    PARAMETER_XFAIL['GRU-' + _attribute] = RECURRENT_BACKWARD['GRU']
for _attribute in ('W_input', 'W_forget', 'W_output', 'W_cell', 'b_input', 'b_forget', 'b_output', 'b_cell'):
    PARAMETER_XFAIL['LSTM-' + _attribute] = RECURRENT_BACKWARD['LSTM']


def mark(case_id, table):
    if case_id in table:
        return [pytest.mark.xfail(strict = True, reason = table[case_id])]
    return []


INPUT_GRADIENT_CASES = [pytest.param(name, id = name, marks = mark(name, INPUT_XFAIL))
                        for name in LAYER_CASES if name != 'Embedding']

PARAMETER_CASES = [pytest.param(name, attribute, id = '{}-{}'.format(name, attribute),
                                marks = mark('{}-{}'.format(name, attribute), PARAMETER_XFAIL))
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

    # a learning rate of 0 leaves the parameters unchanged, so the backward pass is not
    # affected by the update order (that bug has its own test in test_known_bugs.py)
    layer    = adapter.build_layer(factory(), shape, lr = 0., seed = PARAM_SEED)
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

    layer    = adapter.build_layer(factory(), shape, lr = 1., seed = PARAM_SEED)
    upstream = make_upstream(layer, inputs, name)

    def scalar():
        adapter.seed_library_random(DRAW_SEED)
        return float(np.sum(adapter.forward(layer, inputs) * upstream))

    numeric = numerical_gradient(scalar, adapter.parameters(layer)[attribute])

    adapter.seed_library_random(DRAW_SEED)
    analytic = adapter.parameter_gradients(layer, inputs, upstream, lr = 1.)[attribute]

    assert_gradients_close(analytic, numeric)
