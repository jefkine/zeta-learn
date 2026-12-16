# -*- coding: utf-8 -*-
"""FEAT-006 AC-04 (FeedForward: forward against the Python-loop reference and against a Stack of Dense, Activation, Dense; gradients
against central differences; frozen) and the FeedForward part of AC-10 (sequence lengths 1, 3 and 9 on a layer built with 6)."""

import numpy as np
import pytest

import f6common as common

TOL = {'float64': 1e-10, 'float32': 1e-4}

# (id, input shape, units, activation): ranks 2, 3 and 4, units smaller and larger than D, every activation, D = 1
CASES = [('rank2',         (3, 4),       None, 'gelu'),
         ('rank3',         (2, 5, 4),    None, 'gelu'),
         ('rank4',         (2, 3, 2, 4), None, 'gelu'),
         ('units-small',   (2, 5, 4),    2,    'gelu'),
         ('units-large',   (2, 5, 4),    11,   'gelu'),
         ('relu',          (2, 5, 4),    6,    'relu'),
         ('silu',          (2, 5, 4),    6,    'silu'),
         ('tanh',          (2, 5, 4),    6,    'tanh'),
         ('D1',            (2, 5, 1),    None, 'gelu'),
         ('D1-silu',       (3, 4, 1),    3,    'silu')]
CASE_IDS = [c[0] for c in CASES]


def make(shape, units, activation, seed = 7):
    layer = common.make_layer('ff', shape[-1], built_len = 6, units = units, activation = activation, seed = seed)
    layer.build(tuple(shape[1:]))
    common.seed_layer(layer, seed)
    return layer


@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('case', CASES, ids = CASE_IDS)
def test_ac04_forward_equals_the_python_loop_reference(case, dtype):
    """AC-04: forward equals y = output(activation(hidden(x))) computed with math (exact gelu via math.erf, relu, silu, tanh) and fsum products within 1e-10 (float64) and 1e-4 (float32), for inputs of rank 2, 3 and 4, units smaller and larger than D, each activation, D = 1."""
    _, shape, units, activation = case
    common.setup('numpy', 'manual', dtype)
    layer = make(shape, units, activation)
    x     = common.gaussian(shape, 31)
    out   = common.forward_np(layer, x, False)
    ref   = common.ff_ref(x.astype(dtype).astype(np.float64), common.param_arrays(layer), activation)
    assert out.dtype.name == dtype and out.shape == tuple(shape)
    common.assert_close(out, ref, TOL[dtype], 'forward')


@pytest.mark.parametrize('case', CASES, ids = CASE_IDS)
def test_ac04_forward_equals_a_stack_of_dense_activation_dense(case):
    """AC-04: forward equals a Stack of Dense, Activation, Dense given the same weights within 1e-12 (float64)."""
    from ztlearn.dl.layers import Stack, Dense, Activation
    _, shape, units, activation = case
    common.setup('numpy', 'manual', 'float64')
    layer = make(shape, units, activation)
    p = common.param_arrays(layer)
    hidden = p['hidden/weights'].shape[1]
    stack = Stack(Dense(hidden), Activation(activation), Dense(shape[-1]), input_shape = tuple(shape[1:]))
    stack.build()
    dense = [s for s in stack.sublayers() if type(s).__name__ == 'Dense']
    for s, (w, b) in zip(dense, [('hidden/weights', 'hidden/bias'), ('output/weights', 'output/bias')]):
        s.weights.value[...] = p[w]
        s.bias.value[...]    = p[b]
    x = common.gaussian(shape, 32)
    common.assert_close(common.forward_np(layer, x), common.to_np(stack.forward(common.as_input(x), True)), 1e-12, 'stack')


@pytest.mark.parametrize('case', CASES, ids = CASE_IDS)
def test_ac04_returned_and_parameter_gradients_equal_central_differences(case):
    """AC-04: the returned gradient and the four parameter gradients of sum(forward(x) * R) agree with central differences within 1e-6 (manual mode, float64), all configurations of section 8."""
    _, shape, units, activation = case
    common.setup('numpy', 'manual', 'float64')
    layer = make(shape, units, activation)
    x, r = common.gaussian(shape, 41), common.gaussian(shape, 42)
    _, dx, pg = common.manual_pass(layer, x, r)
    assert sorted(pg) == ['hidden/bias', 'hidden/weights', 'output/bias', 'output/weights'] and all(g is not None for g in pg.values())
    assert dx.shape == tuple(shape)
    common.fd_check(layer, x, r, dx, pg)


def test_ac04_backward_chains_the_three_sublayers_in_reverse():
    """AC-04 / section 4: the gradients equal those of the closed form for a 2-D input: dh = g @ W2^T, dz = dh * f'(z) (by central differences of the Python reference), dW2 = a^T g, db2 = column sums of g."""
    import math
    common.setup('numpy', 'manual', 'float64')
    layer = make((3, 4), 6, 'tanh')
    x, g = common.gaussian((3, 4), 5), common.gaussian((3, 4), 6)
    _, dx, pg = common.manual_pass(layer, x, g)
    p = common.param_arrays(layer)
    z = common.dense_forward_ref(x, p['hidden/weights'], p['hidden/bias'])
    a = np.tanh(z)
    dh = np.array(common.mm(g.tolist(), p['output/weights'].T.tolist()))
    dz = dh * (1.0 - np.array([[math.tanh(v) for v in row] for row in z]) ** 2)
    common.assert_close(pg['output/weights'], np.array(common.mm(a.T.tolist(), g.tolist())), 1e-10, 'output/weights')
    common.assert_close(pg['output/bias'], np.array([[math.fsum(c) for c in zip(*g.tolist())]]), 1e-10, 'output/bias')
    common.assert_close(pg['hidden/weights'], np.array(common.mm(x.T.tolist(), dz.tolist())), 1e-10, 'hidden/weights')
    common.assert_close(dx, np.array(common.mm(dz.tolist(), p['hidden/weights'].T.tolist())), 1e-10, 'dx')


@pytest.mark.parametrize('shape', [(2, 5, 4), (3, 4)], ids = ['rank3', 'rank2'])
def test_ac04_frozen_layer_returns_the_input_gradient_and_sets_no_parameter_gradient(shape):
    """AC-04 / section 8: a frozen FeedForward returns the same input gradient as a trainable one within 1e-12, no parameter of any sublayer has a gradient, the trainable one has all four; the flag reaches every sublayer and parameter."""
    common.setup('numpy', 'manual', 'float64')
    live, frozen = make(shape, 6, 'gelu', seed = 3), make(shape, 6, 'gelu', seed = 3)
    frozen.trainable = False
    assert all(s.trainable is False for s in frozen.iter_layers()) and all(p.trainable is False for p in frozen.parameters())
    x, r = common.gaussian(shape, 51), common.gaussian(shape, 52)
    _, dx_live, pg_live = common.manual_pass(live, x, r)
    _, dx_frozen, pg_frozen = common.manual_pass(frozen, x, r)
    common.assert_close(dx_frozen, dx_live, 1e-12, 'dx')
    assert all(g is None for g in pg_frozen.values()) and all(g is not None for g in pg_live.values())
    assert not np.allclose(dx_live, 0.0)


def test_ac04_gradients_are_set_not_added():
    """AC-04: two forward / backward passes on the same data give the same parameter gradients."""
    common.setup('numpy', 'manual', 'float64')
    layer = make((2, 5, 4), None, 'gelu')
    x, r = common.gaussian((2, 5, 4), 1), common.gaussian((2, 5, 4), 2)
    _, _, first = common.manual_pass(layer, x, r)
    first = {k: v.copy() for k, v in first.items()}
    layer.forward(common.as_input(x), True)
    layer.backward(common.as_input(r))
    for k, v in common.grad_arrays(layer).items():
        common.assert_close(v, first[k], 1e-12, k)


# ------------------------------------------------------------------ AC-10

@pytest.mark.parametrize('length', [1, 3, 9])
@pytest.mark.parametrize('activation', ['gelu', 'relu'])
def test_ac10_feedforward_built_for_6_positions_on_other_lengths(length, activation):
    """AC-10: a FeedForward built with (6, 4) gives the reference values (within 1e-10) and finite-difference-checked gradients (within 1e-6) for sequences of length 1, 3 and 9."""
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer('ff', 4, built_len = 6, units = 5, activation = activation)
    x, r = common.gaussian((2, length, 4), 61 + length), common.gaussian((2, length, 4), 71 + length)
    _, dx, pg = common.manual_pass(layer, x, r)
    common.assert_close(common.forward_np(layer, x), common.ff_ref(x, common.param_arrays(layer), activation), 1e-10, 'output')
    assert dx.shape == x.shape
    common.fd_check(layer, x, r, dx, pg)
