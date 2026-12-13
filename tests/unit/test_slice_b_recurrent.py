# -*- coding: utf-8 -*-

import numpy as np
from ztlearn import backend as B
import pytest

from gradcheck import tensor, to_np

from ztlearn.dl.layers import RNN, GRU, LSTM

FACTORIES = {
    'RNN'  : lambda: RNN(3, activation = 'tanh', bptt_truncate = 2),
    'GRU'  : lambda: GRU(3, activation = 'tanh'),
    'LSTM' : lambda: LSTM(3, activation = 'tanh')
}


def build(name):
    B.seed(0)
    layer = FACTORIES[name]()
    layer.build((6, 4))

    return layer


@pytest.mark.parametrize('name', list(FACTORIES))
def test_frozen_layer_returns_same_input_gradient_and_leaves_grads(name):
    layer  = build(name)
    inputs = 0.5 * np.random.RandomState(1).randn(2, 6, 4)
    grad   = 0.3 * np.random.RandomState(2).randn(2, 6, 4)

    layer.forward(tensor(inputs), True)
    trainable_grad = to_np(layer.backward(tensor(grad)))
    assert all(p.grad is not None for p in layer.parameters())

    for p in layer.parameters():
        p.grad = None
    layer.trainable = False
    layer.forward(tensor(inputs), True)
    frozen_grad = to_np(layer.backward(tensor(grad)))

    assert np.allclose(trainable_grad, frozen_grad)
    assert all(p.grad is None for p in layer.parameters())


@pytest.mark.parametrize('name', list(FACTORIES))
def test_output_shape_and_parameter_count(name):
    layer = build(name)
    out   = to_np(layer.forward(tensor(np.zeros((2, 6, 4))), False))

    assert out.shape == (2,) + layer.output_shape
    assert len({p.name for p in layer.parameters()}) == len(layer.parameters())


def test_rnn_longer_than_truncate_runs_and_returns_input_gradient_shape():
    layer  = build('RNN') # bptt_truncate = 2, sequence length 6
    inputs = np.random.RandomState(1).randn(2, 6, 4)
    layer.forward(tensor(inputs), True)

    assert to_np(layer.backward(tensor(np.ones((2, 6, 4))))).shape == inputs.shape
