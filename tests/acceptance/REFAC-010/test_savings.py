# -*- coding: utf-8 -*-
"""REFAC-010 AC-10 and AC-11: the intended savings are real. Calls of the activation classes' methods are counted by wrapping
them (numpy backend, manual mode, float64). The layers' private names are not used."""

import functools
import inspect

import numpy as np
import pytest

import r10common as common

STEPS = 8


def counted(monkeypatch, cls, names, counter, key):
    """ wrap the named plain functions of cls with a counter """
    for name in names:
        original = getattr(cls, name)

        def make(original):
            @functools.wraps(original)
            def wrapper(*args, **kwargs):
                counter[key] = counter.get(key, 0) + 1
                return original(*args, **kwargs)
            return wrapper

        monkeypatch.setattr(cls, name, make(original))


def layer_and_data(kind, steps = STEPS):
    layer = common.make_layer(kind, 6, 5)
    layer.weight_initializer = 'he_uniform'
    layer.build((steps, 4))
    rng = np.random.RandomState(12)
    for p in layer.parameters():
        p.value[...] = rng.uniform(-0.5, 0.5, p.value.shape)
    return layer, 0.8 * rng.randn(3, steps, 4), rng.randn(3, steps, 4)


@pytest.mark.parametrize('kind', ['gru', 'lstm'])
def test_ac10_backward_calls_no_sigmoid_or_tanh_activation(f64, monkeypatch, kind):
    """AC-10: during backward of GRU and LSTM (8 steps), the number of sigmoid and tanh `activation` calls is 0 (the values the
    forward pass stored are used)."""
    from ztlearn.activations import Sigmoid, TanH
    layer, x, g = layer_and_data(kind)
    layer.forward(common.as_input(x), True)

    counts = {}
    counted(monkeypatch, Sigmoid, ['activation'], counts, 'sigmoid')
    counted(monkeypatch, TanH, ['activation'], counts, 'tanh')
    dx = layer.backward(common.as_input(g))
    assert tuple(dx.shape) == x.shape
    assert counts.get('sigmoid', 0) == 0, counts
    assert counts.get('tanh', 0) == 0, counts


@pytest.mark.parametrize('kind,limit', [('gru', 2), ('lstm', 3)])
def test_ac10_forward_sigmoid_evaluations_per_step(f64, monkeypatch, kind, limit):
    """AC-10: during one forward, at most 2 sigmoid evaluations per time step for GRU and at most 3 for LSTM."""
    from ztlearn.activations import Sigmoid
    layer, x, g = layer_and_data(kind)
    counts = {}
    counted(monkeypatch, Sigmoid, ['activation'], counts, 'sigmoid')
    layer.forward(common.as_input(x), True)
    assert 1 <= counts.get('sigmoid', 0) <= limit * STEPS, counts


@pytest.mark.parametrize('kind', ['gru', 'lstm'])
def test_ac10_counters_do_count(f64, monkeypatch, kind):
    """AC-10 (control): the wrapped method is the one the layer calls: the forward pass is counted at least once."""
    from ztlearn.activations import Sigmoid
    layer, x, g = layer_and_data(kind, steps = 2)
    counts = {}
    counted(monkeypatch, Sigmoid, ['activation'], counts, 'sigmoid')
    layer.forward(common.as_input(x), True)
    assert counts.get('sigmoid', 0) >= 1


# ------------------------------------------------------------------ AC-11

def public_functions(cls):
    return [n for n, v in vars(cls).items() if not n.startswith('_') and inspect.isfunction(v)]


def derivative_calls(monkeypatch, trunc, steps = 24):
    """ the number of (outermost) calls of any public method of the activation object during RNN.backward. Nested calls (a method
    of ActivationFunction calling a method of TanH, or TanH.derivative calling TanH.activation) count once. """
    from ztlearn.activations import ActivationFunction, TanH
    layer = common.make_layer('rnn', 5, trunc)
    layer.weight_initializer = 'he_uniform'
    layer.build((steps, 4))
    rng = np.random.RandomState(13)
    for p in layer.parameters():
        p.value[...] = rng.uniform(-0.5, 0.5, p.value.shape)
    x, g = 0.8 * rng.randn(2, steps, 4), rng.randn(2, steps, 4)
    layer.forward(common.as_input(x), True)

    state = {'depth': 0, 'calls': 0}

    def wrap(original):
        @functools.wraps(original)
        def wrapper(*args, **kwargs):
            if state['depth'] == 0:
                state['calls'] += 1
            state['depth'] += 1
            try:
                return original(*args, **kwargs)
            finally:
                state['depth'] -= 1
        return wrapper

    for cls in (ActivationFunction, TanH):
        for name in public_functions(cls):
            monkeypatch.setattr(cls, name, wrap(getattr(cls, name)))
    layer.backward(common.as_input(g))
    return state['calls']


def test_ac11_rnn_backward_activation_derivative_calls_do_not_grow_with_steps_times_truncation(f64, monkeypatch):
    """AC-11: with 24 steps, the number of calls of the activation's derivative (any public method of the activation object, outermost
    calls) during backward with bptt_truncate = 24 is at most 4 times the number with bptt_truncate = 1 plus 30."""
    short = derivative_calls(monkeypatch, 1)
    monkeypatch.undo()
    long_ = derivative_calls(monkeypatch, 24)
    assert short >= 1 and long_ >= 1, (short, long_)
    assert long_ <= 4 * short + 30, 'truncation 24: {} calls, truncation 1: {} calls'.format(long_, short)


def test_ac11_scaling_with_48_steps_discriminates_the_old_loop(f64, monkeypatch):
    """AC-11 (strengthened, same bound 4 * short + 30): with 24 steps the old nested loop makes 300 calls against 69 (bound 306), so
    the spec's own case cannot tell it from a batched backward; with 48 steps it makes 1176 against 141 (bound 594)."""
    short = derivative_calls(monkeypatch, 1, steps = 48)
    monkeypatch.undo()
    long_ = derivative_calls(monkeypatch, 48, steps = 48)
    assert long_ <= 4 * short + 30, 'truncation 48: {} calls, truncation 1: {} calls'.format(long_, short)


def test_ac11_the_wrapped_methods_exist_and_are_called(f64, monkeypatch):
    """AC-11 (control): the activation object has public methods and backward of a short RNN calls at least one of them."""
    from ztlearn.activations import ActivationFunction
    assert 'backward' in public_functions(ActivationFunction)
    assert derivative_calls(monkeypatch, 1, steps = 3) >= 1
