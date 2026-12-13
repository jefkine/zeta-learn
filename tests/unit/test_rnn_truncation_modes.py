# -*- coding: utf-8 -*-
"""DOC-011: RNN bptt_truncate applies in manual mode only; auto mode gives the full gradient."""

import numpy as np
import pytest

from gradcheck import tensor, to_np, numerical_parameter_gradient, assert_gradients_close

from ztlearn import backend as B
from ztlearn import differentiation
from ztlearn.dl.layers.recurrent import RNN
from ztlearn.dl.models import Sequential

BATCH, DIM, UNITS = 3, 4, 5


@pytest.fixture(autouse = True)
def restore_settings():
    mode, floatx = B.get_differentiation(), B.floatx()
    B.set_floatx('float64')
    try:
        yield
    finally:
        B.set_differentiation(mode)
        B.set_floatx(floatx)


def data(steps, seed = 4):
    rng = np.random.RandomState(seed)
    return rng.randn(BATCH, steps, DIM), rng.randn(BATCH, steps, DIM)


def make_model(steps, truncate, weights = None):
    B.seed(11)
    model = Sequential(init_method = 'he_normal')
    model.add(RNN(UNITS, bptt_truncate = truncate, input_shape = (steps, DIM)))
    model.compile(loss = 'mse', optimizer = 'sgd')
    params = {p.name.split('/')[1]: p for p in model.parameters()}
    if weights is not None:
        for name, value in weights.items():
            params[name].value = tensor(value.copy(), B.dtype(params[name].value))
    return model, params


def weights_of(steps):
    _, params = make_model(steps, 1)
    return {n: np.array(to_np(p.value), dtype = np.float64) for n, p in params.items()}


def gradients(mode, steps, truncate, weights, x, y):
    B.set_differentiation(mode)
    model, params = make_model(steps, truncate, weights)
    differentiation.get_engine().gradients(model, model.objective, tensor(x), tensor(y))
    return {n: np.array(to_np(p.grad), dtype = np.float64) for n, p in params.items()}


def max_diff(a, b, names = None):
    return max(float(np.abs(a[n] - b[n]).max()) for n in (names or a))


@pytest.mark.parametrize('steps, truncate', [(4, 5), (6, 5), (5, 4)])
def test_modes_agree_when_truncation_covers_the_sequence(steps, truncate):
    assert steps - 1 <= truncate
    x, y = data(steps)
    w    = weights_of(steps)
    man  = gradients('manual', steps, truncate, w, x, y)
    auto = gradients('auto',   steps, truncate, w, x, y)
    assert max_diff(man, auto) < 1e-10


def test_modes_differ_when_truncation_cuts_the_sequence():
    steps, truncate = 8, 2
    assert steps - 1 > truncate
    x, y = data(steps)
    w    = weights_of(steps)
    man  = gradients('manual', steps, truncate, w, x, y)
    auto = gradients('auto',   steps, truncate, w, x, y)
    assert max_diff(man, auto, ['W_recur']) > 1e-6


def test_auto_equals_manual_without_truncation():
    steps, truncate = 8, 2
    x, y = data(steps)
    w    = weights_of(steps)
    auto = gradients('auto',   steps, truncate, w, x, y)
    full = gradients('manual', steps, steps - 1, w, x, y)
    assert max_diff(auto, full) < 1e-10


def test_auto_gradient_is_the_true_gradient_on_a_long_sequence():
    steps, truncate = 8, 2
    x, y = data(steps)
    w    = weights_of(steps)
    B.set_differentiation('auto')
    model, params = make_model(steps, truncate, w)
    differentiation.get_engine().gradients(model, model.objective, tensor(x), tensor(y))
    analytic = {n: to_np(p.grad) for n, p in params.items()}

    def loss():
        # forward value of the loss only; no gradients are taken here
        return float(model.objective.forward(model.forward(tensor(x), training = True), tensor(y)))

    for name in ('W_recur', 'W_input'):
        numeric = numerical_parameter_gradient(loss, params[name])
        assert_gradients_close(analytic[name], numeric, atol = 1e-6)
