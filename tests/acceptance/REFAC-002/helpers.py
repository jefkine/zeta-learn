# -*- coding: utf-8 -*-
"""Shared helpers for the REFAC-002 acceptance tests (own finite-difference code; nothing is
imported from tests/unit)."""

import numpy as np

from ztlearn.dl.layers import (Dense, Conv2D, ConvLoop2D, Embedding, BatchNormalization,
                               LayerNormalization1D, RNN, GRU, LSTM)

PARAM_NAMES = {
    'Dense'                : ['weights', 'bias'],
    'Conv2D'               : ['weights', 'bias'],
    'ConvLoop2D'           : ['weights', 'bias'],
    'Embedding'            : ['weights'],
    'BatchNormalization'   : ['gamma', 'beta'],
    'LayerNormalization1D' : ['gamma', 'beta'],
    'RNN'                  : ['W_input', 'W_output', 'W_recur', 'b_input', 'b_output'],
    'GRU'                  : ['W_update', 'W_reset', 'W_cell', 'W_final',
                              'b_update', 'b_reset', 'b_cell', 'b_final'],
    'LSTM'                 : ['W_input', 'W_forget', 'W_output', 'W_cell', 'W_final',
                              'b_input', 'b_forget', 'b_output', 'b_cell', 'b_final']
}

# case id -> (factory, per-sample input shape, batch size, input scale, integer inputs?, class name)
LAYER_CASES = {
    'Dense'                 : (lambda: Dense(3),                                                      (4,),      3, 1.0, False, 'Dense'),
    'Conv2D'                : (lambda: Conv2D(filters = 3, kernel_size = (3, 3), padding = 'same'),   (2, 5, 5), 2, 1.0, False, 'Conv2D'),
    'ConvLoop2D'            : (lambda: ConvLoop2D(filters = 2, kernel_size = (3, 3)),                 (2, 6, 6), 2, 1.0, False, 'ConvLoop2D'),
    'Embedding'             : (lambda: Embedding(5, 3, input_length = 4),                             (4,),      2, 1.0, True,  'Embedding'),
    'BatchNormalization-1d' : (lambda: BatchNormalization(),                                          (3,),      4, 1.0, False, 'BatchNormalization'),
    'BatchNormalization-3d' : (lambda: BatchNormalization(),                                          (2, 3, 3), 3, 1.0, False, 'BatchNormalization'),
    'LayerNormalization1D'  : (lambda: LayerNormalization1D(),                                        (4,),      3, 1.0, False, 'LayerNormalization1D'),
    'RNN'                   : (lambda: RNN(3, activation = 'tanh'),                                   (3, 4),    2, 0.5, False, 'RNN'),
    'GRU'                   : (lambda: GRU(3, activation = 'tanh'),                                   (3, 4),    2, 0.5, False, 'GRU'),
    'LSTM'                  : (lambda: LSTM(3, activation = 'tanh'),                                  (3, 4),    2, 0.5, False, 'LSTM')
}


def build(layer, shape, seed = 11, randomize = True):
    """ build a layer on a per-sample shape; optionally overwrite every parameter in place with
    uniform values in [-0.5, 0.5) so that biases are not all zero """
    if hasattr(layer, 'weight_initializer'):
        layer.weight_initializer = 'he_uniform'
    layer.build(shape)
    if randomize:
        rng = np.random.RandomState(seed)
        for p in layer.parameters():
            p.value[...] = rng.uniform(-0.5, 0.5, p.value.shape)
    return layer


def make_inputs(case, seed = 3):
    factory, shape, batch, scale, ints, _ = LAYER_CASES[case]
    rng = np.random.RandomState(seed)
    if ints:
        return rng.randint(0, 5, size = (batch,) + shape)
    return scale * rng.randn(batch, *shape)


def numeric_grad(f, x, eps = 1e-6):
    """ central finite differences of the scalar function f with respect to the array x (in place
    perturbation, restored afterwards) """
    grad = np.zeros(x.shape, dtype = float)
    it   = np.nditer(x, flags = ['multi_index'], op_flags = ['readwrite'])
    while not it.finished:
        idx       = it.multi_index
        old       = x[idx]
        x[idx]    = old + eps
        plus      = f()
        x[idx]    = old - eps
        minus     = f()
        x[idx]    = old
        grad[idx] = (plus - minus) / (2. * eps)
        it.iternext()
    return grad


def close(a, b, tol = 1e-5):
    return np.allclose(a, b, rtol = tol, atol = tol)


def check_layer_gradients(layer, x, grad_scale = 1.0, seed = 21, training = True, check_input = True):
    """ compare backward results with finite differences of S = sum(forward(x) * G).
    Returns a list of failure descriptions (empty when everything matches). """
    out = layer.forward(x, training)
    G   = grad_scale * np.random.RandomState(seed).uniform(-1., 1., out.shape)

    layer.forward(x, training)
    dx = layer.backward(G)

    def scalar():
        return float(np.sum(layer.forward(x, training) * G))

    problems = []
    if check_input:
        xf = x.astype(float).copy()

        def scalar_x():
            return float(np.sum(layer.forward(xf, training) * G))

        num = numeric_grad(scalar_x, xf)
        if not close(dx, num):
            problems.append('input gradient: max abs diff {:.3g}'.format(np.max(np.abs(dx - num))))

    for p in layer.parameters():
        layer.forward(x, training)
        layer.backward(G)
        analytic = None if p.grad is None else np.array(p.grad)
        num      = numeric_grad(scalar, p.value)
        if analytic is None:
            problems.append('{}: grad is None'.format(p.name))
        elif analytic.shape != p.value.shape:
            problems.append('{}: grad shape {} != value shape {}'.format(p.name, analytic.shape, p.value.shape))
        elif not close(analytic, num):
            problems.append('{}: max abs diff {:.3g}'.format(p.name, np.max(np.abs(analytic - num))))
    return problems
