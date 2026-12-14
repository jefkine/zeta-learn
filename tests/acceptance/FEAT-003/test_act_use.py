# -*- coding: utf-8 -*-
"""FEAT-003 AC-05: the activations used in models. Parameter gradients (manual mode, float64) against central differences of the
loss, and the same models in auto mode against manual mode."""

import numpy as np
import pytest

import f3common as common


def build(kind, name = 'gelu'):
    from ztlearn.dl.models import Sequential
    from ztlearn.dl import layers as L
    model = Sequential(init_method = 'he_uniform')
    if kind == 'activation':
        for layer in [L.Dense(4, input_shape = (3,)), L.Activation(name), L.Dense(2)]:
            model.add(layer)
        shape = (5, 3)
    elif kind == 'dense':
        for layer in [L.Dense(4, activation = name, input_shape = (3,)), L.Dense(2)]:
            model.add(layer)
        shape = (5, 3)
    elif kind == 'stack':
        for layer in [L.Stack(L.Dense(5, activation = name), L.Dense(3), input_shape = (4,)), L.Dense(2)]:
            model.add(layer)
        shape = (5, 4)
    elif kind == 'residual':
        for layer in [L.Residual(L.Dense(4, activation = name), L.Dense(4), input_shape = (4,)), L.Dense(2)]:
            model.add(layer)
        shape = (5, 4)
    else:
        cls = {'rnn': lambda: L.RNN(3, activation = name, bptt_truncate = 10, input_shape = (4, 3)),
               'gru': lambda: L.GRU(3, activation = name, input_shape = (4, 3)),
               'lstm': lambda: L.LSTM(3, activation = name, input_shape = (4, 3))}[kind]
        model.add(cls())
        shape = (3, 4, 3)
    model.compile(loss = 'mse', optimizer = common.optimizer())
    common.seed_params(model.parameters(), 61)
    x = common.gaussian(shape, 62, 0.8)
    y = common.gaussian(common.to_np(model.predict(x)).shape, 63, 0.5)
    return model, x, y


def grads(model, x, y):
    loss, g = common.engine_grads(model, x, y, model.objective)
    return loss, g


KINDS = ['activation', 'dense', 'stack', 'residual', 'rnn', 'gru', 'lstm']
CASES = [(k, 'gelu') for k in KINDS] + [('activation', 'silu'), ('activation', 'swish'), ('dense', 'silu'), ('dense', 'swish'), ('stack', 'silu')]
IDS   = ['{}-{}'.format(k, n) for k, n in CASES]


@pytest.mark.parametrize('kind, name', CASES, ids = IDS)
def test_ac05_the_models_build_and_name_the_activation(kind, name):
    """AC-05: each model builds; the activation layer of the name is in it (Activation child or appended Activation layer)."""
    common.setup('numpy', 'manual', 'float64')
    model, x, y = build(kind, name)
    activations = [l for l in model.all_layers() if type(l).__name__ == 'Activation']
    assert any(l.activation_name == name for l in activations), [l.name for l in model.all_layers()]
    assert model.parameters()


@pytest.mark.parametrize('kind, name', CASES, ids = IDS)
def test_ac05_manual_gradients_equal_central_differences(kind, name):
    """AC-05: in manual mode every parameter gradient equals the central difference (h = 1e-6) of the loss within 1e-5 (float64)."""
    common.setup('numpy', 'manual', 'float64')
    model, x, y = build(kind, name)
    loss, g = grads(model, x, y)
    assert abs(loss - model.test_on_batch(x, y)[0]) <= 1e-12
    assert sorted(g) == sorted(p.name for p in model.parameters())
    for p in model.parameters():
        original = common.to_np(p.value)

        def probe(v, p = p):
            p.value[...] = v
            return model.test_on_batch(x, y)[0]

        num = common.fd_grad(probe, original)
        p.value[...] = original
        common.assert_close(g[p.name], num, atol = 1e-5, label = '{} {}'.format(kind, p.name))
        assert np.any(np.abs(g[p.name]) > 1e-9), p.name + ' has a zero gradient'


@pytest.mark.parametrize('kind, name', CASES, ids = IDS)
def test_ac05_auto_gradients_equal_manual_gradients(kind, name):
    """AC-05: the same model gives the same parameter gradients in auto mode within 1e-8 (the RNN has bptt_truncate = 10, so no truncation)."""
    common.setup('numpy', 'manual', 'float64')
    model, x, y = build(kind, name)
    loss_m, manual = grads(model, x, y)
    common.setup('numpy', 'auto', 'float64')
    loss_a, auto = grads(model, x, y)
    assert abs(loss_a - loss_m) <= 1e-8
    assert sorted(auto) == sorted(manual)
    for n in manual:
        common.assert_close(auto[n], manual[n], atol = 1e-8, label = '{} {}'.format(kind, n))
