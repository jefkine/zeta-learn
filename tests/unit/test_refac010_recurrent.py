# -*- coding: utf-8 -*-
"""REFAC-010 slice 2: the batched backward passes of the recurrent layers (all backends and modes)."""

import numpy as np
import pytest

from gradcheck import tensor, to_np, numerical_gradient, numerical_parameter_gradient, assert_gradients_close
from layer_adapter import build_layer, parameters, forward, backward

from ztlearn import backend as B
from ztlearn.activations import ActivationFunction
from ztlearn.dl.layers.recurrent import RNN, GRU, LSTM

BATCH, STEPS, DIM, UNITS = 3, 6, 4, 5


def data(seed = 1):
    rng = np.random.RandomState(seed)
    return 0.8 * rng.randn(BATCH, STEPS, DIM), rng.randn(BATCH, STEPS, DIM)


# ------------------------------------------------------------------ RNN against the per-(output step, depth) loop

def reference_derivative(name, a, g):
    """ activation derivative applied to g, written out in numpy """
    if name == 'tanh':
        return g * (1. - np.tanh(a) ** 2)
    if name == 'relu':
        return g * (a > 0)
    if name == 'softmax':
        p = np.exp(a - a.max(axis = -1, keepdims = True))
        p = p / p.sum(axis = -1, keepdims = True)
        return p * (g - (g * p).sum(axis = -1, keepdims = True))
    raise ValueError(name)


def rnn_reference(layer, name, x, g, truncate):
    """ truncated BPTT as the original nested loop: for every output step, walk back at most `truncate` steps """
    w = {n: to_np(p.value) for n, p in parameters(layer).items()}
    N, T, D = x.shape
    a, s = [], [np.zeros((N, UNITS))]
    for t in range(T):
        a.append(x[:, t] @ w['W_input'].T + s[-1] @ w['W_recur'].T + w['b_input'])
        if name == 'tanh':
            s.append(np.tanh(a[-1]))
        elif name == 'relu':
            s.append(np.maximum(a[-1], 0.))
        else:
            e = np.exp(a[-1] - a[-1].max(axis = -1, keepdims = True))
            s.append(e / e.sum(axis = -1, keepdims = True))
    grads = {n: np.zeros_like(v) for n, v in w.items()}
    dx = np.zeros_like(x)
    for t in range(T - 1, -1, -1):
        grads['W_output'] += g[:, t].T @ s[t + 1]
        grads['b_output'] += g[:, t].sum(axis = 0)
        dstate = reference_derivative(name, a[t], g[:, t] @ w['W_output'])
        for tt in range(t, max(0, t - truncate) - 1, -1):
            grads['W_input'] += dstate.T @ x[:, tt]
            grads['W_recur'] += dstate.T @ s[tt]
            grads['b_input'] += dstate.sum(axis = 0)
            dx[:, tt] += dstate @ w['W_input']
            if tt == 0:
                break
            dstate = reference_derivative(name, a[tt - 1], dstate @ w['W_recur'])
    return dx, grads


@pytest.mark.parametrize('name', ['tanh', 'relu', 'softmax'])
@pytest.mark.parametrize('truncate', [1, 3, STEPS, 20])
def test_rnn_backward_matches_the_nested_loop(name, truncate):
    layer = build_layer(RNN(UNITS, activation = name, bptt_truncate = truncate), (STEPS, DIM), seed = 3)
    x, g  = data()
    forward(layer, x)
    dx = backward(layer, g)

    want_dx, want = rnn_reference(layer, name, x, g, truncate)
    assert np.allclose(dx, want_dx, rtol = 1e-10, atol = 1e-12)
    for pname, p in parameters(layer).items():
        assert np.allclose(to_np(p.grad), want[pname], rtol = 1e-10, atol = 1e-12), pname


def test_rnn_gradient_is_exactly_zero_beyond_the_truncation():
    layer = build_layer(RNN(UNITS, bptt_truncate = 2), (STEPS, DIM), seed = 4)
    x, _  = data()
    g     = np.zeros_like(x)
    g[:, 4] = 1.
    forward(layer, x)
    dx = backward(layer, g)
    assert np.all(dx[:, :2] == 0.)
    assert np.all(np.abs(dx[:, 2]) > 0.)
    assert np.all(dx[:, 5] == 0.)


# ------------------------------------------------------------------ GRU and LSTM

CONFIGS = {
    'gru_default'     : lambda: GRU(UNITS),
    'lstm_default'    : lambda: LSTM(UNITS),
    'gru_relu_cell'   : lambda: GRU(UNITS, activation = 'relu', gate_activation = 'tanh'),
    'lstm_elu_cell'   : lambda: LSTM(UNITS, activation = 'elu', gate_activation = 'sigmoid'),
    'lstm_tanh_gates' : lambda: LSTM(UNITS, gate_activation = 'tanh'),
}


@pytest.mark.parametrize('key', sorted(CONFIGS))
def test_gate_layers_match_finite_differences(key):
    # relu, elu and tanh gates take the path that uses the stored pre-activations, not the stored outputs
    layer = build_layer(CONFIGS[key](), (STEPS, DIM), seed = 5)
    x, r  = data(6)

    def loss():
        return float(np.sum(forward(layer, x) * r))

    forward(layer, x)
    dx = backward(layer, r)
    holder = {'x': x.copy()}

    def loss_x():
        return float(np.sum(forward(layer, holder['x']) * r))

    assert_gradients_close(dx, numerical_gradient(loss_x, holder['x']), atol = 1e-6)

    forward(layer, x)
    backward(layer, r)
    for name, p in parameters(layer).items():
        analytic = to_np(p.grad)
        assert analytic.shape == tuple(to_np(p.value).shape), name
        assert_gradients_close(analytic, numerical_parameter_gradient(loss, p), atol = 1e-6)


@pytest.mark.parametrize('key', ['gru_default', 'lstm_default', 'gru_relu_cell'])
def test_frozen_layer_sets_no_gradient_and_returns_the_same_input_gradient(key):
    x, g      = data(7)
    trainable = build_layer(CONFIGS[key](), (STEPS, DIM), seed = 8)
    frozen    = build_layer(CONFIGS[key](), (STEPS, DIM), seed = 8)
    frozen.trainable = False

    forward(trainable, x)
    forward(frozen, x)
    assert np.allclose(backward(trainable, g), backward(frozen, g), rtol = 0, atol = 1e-14)
    assert all(p.grad is None for p in parameters(frozen).values())
    assert all(p.grad is not None for p in parameters(trainable).values())


def test_one_step_and_one_sample():
    for make in (lambda: GRU(UNITS), lambda: LSTM(UNITS), lambda: RNN(UNITS)):
        layer = build_layer(make(), (1, DIM), seed = 9)
        x     = np.random.RandomState(1).randn(1, 1, DIM)
        out   = forward(layer, x)
        assert out.shape == (1, 1, DIM)
        assert backward(layer, np.ones_like(out)).shape == (1, 1, DIM)


# ------------------------------------------------------------------ the activation helper the layers use

@pytest.mark.parametrize('name', ['sigmoid', 'tanh', 'relu', 'elu', 'leaky_relu', 'softplus'])
def test_elementwise_derivative_equals_backward_with_ones(name):
    act = ActivationFunction(name)
    a   = np.linspace(-3., 3., 13).reshape(1, 13)
    out = act.forward(tensor(a))
    got = to_np(act.elementwise_derivative(tensor(a), out))
    want = to_np(act.backward(tensor(a), tensor(np.ones_like(a))))
    assert act.is_elementwise
    assert np.allclose(got, want, rtol = 1e-12, atol = 1e-14)


def test_softmax_is_not_elementwise_and_gru_lstm_refuse_it():
    act = ActivationFunction('softmax')
    assert not act.is_elementwise
    with pytest.raises(NotImplementedError):
        act.elementwise_derivative(tensor(np.zeros((2, 3))), tensor(np.zeros((2, 3))))

    layer = build_layer(GRU(UNITS, activation = 'softmax'), (STEPS, DIM), seed = 2)
    x, g  = data()
    forward(layer, x)
    with pytest.raises(NotImplementedError):
        backward(layer, g)


@pytest.mark.parametrize('make', [lambda: RNN(UNITS), lambda: GRU(UNITS), lambda: LSTM(UNITS)], ids = ['RNN', 'GRU', 'LSTM'])
def test_recurrent_parameter_gradients_own_their_data(make):
    layer = build_layer(make(), (STEPS, DIM), seed = 3)
    x, g  = data(9)
    forward(layer, x)
    backward(layer, g)
    for name, p in parameters(layer).items():
        base = to_np(p.grad).base   # numpy: None when the array owns its data; torch: the tensor behind the numpy view
        assert base is None or (not isinstance(base, np.ndarray) and B.size(base) == B.size(p.grad)), name
