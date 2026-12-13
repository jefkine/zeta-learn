# -*- coding: utf-8 -*-
"""REFAC-010 AC-04 and AC-05: the maths of the recurrent layers, checked without the recorded values: central finite
differences (float64), and the meaning of truncated backpropagation through time."""

import numpy as np
import pytest

import r10common as common

# a small problem: batch 2, 4 steps, 3 inputs, 4 hidden units
B_, T_, D_, H_ = 2, 4, 3, 4

FD_LAYERS = [('rnn', 4), ('rnn', 10), ('gru', None), ('lstm', None)]


def make(kind, trunc, steps = T_, batch = B_, inputs = D_, units = H_, seed = 0):
    layer = common.make_layer(kind, units, trunc)
    layer.weight_initializer = 'he_uniform'
    layer.build((steps, inputs))
    rng = np.random.RandomState(31 + seed)
    for p in layer.parameters():
        p.value[...] = rng.uniform(-0.6, 0.6, p.value.shape)
    x = 0.8 * rng.randn(batch, steps, inputs)
    r = rng.randn(batch, steps, inputs)
    return layer, x, r


def loss(layer, x, r):
    return float(np.sum(common.to_np(layer.forward(x.copy(), True)) * r))


@pytest.mark.parametrize('kind,trunc', FD_LAYERS, ids = [common.config_id(k, t, 'fd') for k, t in FD_LAYERS])
def test_ac04_input_gradient_matches_finite_differences(f64, kind, trunc):
    """AC-04: the input gradient of sum(forward(x) * R) agrees with central differences within 1e-6."""
    layer, x, r = make(kind, trunc)
    layer.forward(x.copy(), True)
    dx = common.to_np(layer.backward(r.copy()))
    fd = np.zeros_like(x)
    eps = 1e-6
    for idx in np.ndindex(*x.shape):
        xp, xm = x.copy(), x.copy()
        xp[idx] += eps
        xm[idx] -= eps
        fd[idx] = (loss(layer, xp, r) - loss(layer, xm, r)) / (2. * eps)
    assert dx.shape == x.shape
    assert np.max(np.abs(dx - fd)) <= 1e-6, float(np.max(np.abs(dx - fd)))


@pytest.mark.parametrize('kind,trunc', FD_LAYERS, ids = [common.config_id(k, t, 'fd') for k, t in FD_LAYERS])
def test_ac04_parameter_gradients_match_finite_differences(f64, kind, trunc):
    """AC-04: every parameter gradient agrees with central differences within 1e-6."""
    layer, x, r = make(kind, trunc)
    layer.forward(x.copy(), True)
    layer.backward(r.copy())
    eps = 1e-6
    for p in layer.parameters():
        assert p.grad is not None, p.name
        grad = common.to_np(p.grad)
        assert grad.shape == p.value.shape and grad.dtype == np.float64, p.name
        fd = np.zeros(p.value.shape)
        for idx in np.ndindex(*p.value.shape):
            old = float(p.value[idx])
            p.value[idx] = old + eps
            plus = loss(layer, x, r)
            p.value[idx] = old - eps
            minus = loss(layer, x, r)
            p.value[idx] = old
            fd[idx] = (plus - minus) / (2. * eps)
        assert np.max(np.abs(grad - fd)) <= 1e-6, '{} {:.3g}'.format(p.name, float(np.max(np.abs(grad - fd))))


def test_ac04_one_step_and_batch_of_one(f64):
    """AC-04 / section 8: finite differences also hold for one time step and a batch of one (all three layers), with
    a hidden size different from the input size."""
    for kind, trunc in FD_LAYERS:
        layer, x, r = make(kind, trunc, steps = 1, batch = 1, inputs = 3, units = 5, seed = 1)
        layer.forward(x.copy(), True)
        dx = common.to_np(layer.backward(r.copy()))
        eps = 1e-6
        fd  = np.zeros_like(x)
        for idx in np.ndindex(*x.shape):
            xp, xm = x.copy(), x.copy()
            xp[idx] += eps
            xm[idx] -= eps
            fd[idx] = (loss(layer, xp, r) - loss(layer, xm, r)) / (2. * eps)
        assert np.max(np.abs(dx - fd)) <= 1e-6, kind


# ------------------------------------------------------------------ AC-05

STEPS = 8


def rnn_input_gradient(trunc, t, steps = STEPS, seed = 0):
    layer, x, r = make('rnn', trunc, steps = steps, batch = 3, inputs = 4, units = 6, seed = seed)
    g = np.zeros_like(r)
    g[:, t] = r[:, t] + 1.   # non-zero at step t only
    layer.forward(x.copy(), True)
    return common.to_np(layer.backward(g))


@pytest.mark.parametrize('trunc', [1, 3, 5])
@pytest.mark.parametrize('t', [0, 1, 3, 5, 7])
def test_ac05_truncation_keeps_its_meaning(f64, trunc, t):
    """AC-05: with upstream gradient non-zero only at step t, the input gradient is zero at every step earlier than t - trunc and
    non-zero at step t - trunc (when it exists); it is non-zero at every step from t - trunc to t."""
    dx = rnn_input_gradient(trunc, t)
    assert dx.shape == (3, STEPS, 4)
    first = t - trunc
    for step in range(STEPS):
        size = float(np.max(np.abs(dx[:, step])))
        if step > t:
            assert size <= 1e-14, 'step {} after t = {} is {}'.format(step, t, size)
        elif step < first:
            assert size <= 1e-14, 'step {} is older than t - truncation = {}: {}'.format(step, first, size)
        else:
            assert size > 1e-12, 'step {} within reach of t = {} (truncation {}) is {}'.format(step, t, trunc, size)


@pytest.mark.parametrize('trunc', [8, 9, 20, 100])
def test_ac05_full_reach_when_truncation_is_at_least_the_steps(f64, trunc):
    """AC-05: with a truncation of at least the number of steps, the gradient of the last step reaches step 0."""
    dx = rnn_input_gradient(trunc, STEPS - 1)
    assert float(np.max(np.abs(dx[:, 0]))) > 1e-12


@pytest.mark.parametrize('trunc', [9, 12, 20, 1000])
def test_ac05_truncation_larger_than_steps_equals_truncation_equal_to_steps(f64, trunc):
    """AC-05: bptt_truncate larger than the number of steps gives the same gradients as one equal to it (input and every parameter)."""
    results = []
    for k in (STEPS, trunc):
        layer, x, r = make('rnn', k, steps = STEPS, batch = 3, inputs = 4, units = 6)
        layer.forward(x.copy(), True)
        dx = common.to_np(layer.backward(r.copy()))
        results.append((dx, [common.to_np(p.grad) for p in layer.parameters()]))
    common.assert_close(results[1][0], results[0][0], 1e-12, 1e-14, 'dx')
    for a, b in zip(results[1][1], results[0][1]):
        common.assert_close(a, b, 1e-12, 1e-14, 'param grad')


def test_ac05_truncation_changes_the_parameter_gradient(f64):
    """AC-05: truncation is not a no-op: truncation 1 and truncation 8 give different recurrent weight gradients."""
    grads = []
    for k in (1, 8):
        layer, x, r = make('rnn', k, steps = STEPS, batch = 3, inputs = 4, units = 6)
        layer.forward(x.copy(), True)
        layer.backward(r.copy())
        grads.append(common.to_np(layer.W_recur.grad))
    assert np.max(np.abs(grads[0] - grads[1])) > 1e-6


def test_ac05_truncation_one_equals_the_direct_formula(f64):
    """AC-05: for truncation 1 the gradient of the input at step t from the output at step t is
    ((g_t W_output) * tanh'(a_t)) W_input and from step t - 1 one factor through W_recur (computed here from the equations)."""
    layer, x, r = make('rnn', 1, steps = 3, batch = 2, inputs = 4, units = 5)
    layer.forward(x.copy(), True)
    dx = common.to_np(layer.backward(r.copy()))

    Wi, Wr, Wo = (common.to_np(layer.W_input.value), common.to_np(layer.W_recur.value), common.to_np(layer.W_output.value))
    bi = common.to_np(layer.b_input.value)
    h, hs, pre = np.zeros((2, 5)), [], []
    for t in range(3):
        a = x[:, t] @ Wi.T + h @ Wr.T + bi
        h = np.tanh(a)
        pre.append(a)
        hs.append(h)
    want = np.zeros_like(x)
    for t in range(3):
        d = (r[:, t] @ Wo) * (1. - np.tanh(pre[t]) ** 2)
        want[:, t] += d @ Wi
        if t >= 1:
            d2 = (d @ Wr) * (1. - np.tanh(pre[t - 1]) ** 2)
            want[:, t - 1] += d2 @ Wi
    common.assert_close(dx, want, 1e-10, 1e-12, 'dx')
