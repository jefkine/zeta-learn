# -*- coding: utf-8 -*-
"""REFAC-003 slice A2: recurrent layers built on the backend."""

import ast
import os

import numpy as np
from ztlearn import backend as B
import pytest

from gradcheck import tensor, to_np

from ztlearn.dl.layers.recurrent import RNN, GRU, LSTM

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DIR  = os.path.join(ROOT, 'ztlearn', 'dl', 'layers', 'recurrent')

STEPS, DIM, UNITS, BATCH = 4, 3, 5, 2


def make(cls):
    B.seed(7)
    kw    = {'bptt_truncate': STEPS} if cls is RNN else {}
    layer = cls(UNITS, **kw)
    layer.weight_initializer = 'glorot_uniform'
    layer.build((STEPS, DIM))
    return layer


def loss_and_grads(layer, x, w):
    out  = to_np(layer.forward(tensor(x), True))
    grad = to_np(layer.backward(tensor(w)))
    return float(np.sum(out * w)), grad


@pytest.mark.parametrize('cls', [RNN, GRU, LSTM])
def test_shapes(cls):
    layer = make(cls)
    x     = np.random.RandomState(0).randn(BATCH, STEPS, DIM)
    out   = to_np(layer.forward(tensor(x), True))
    assert out.shape == (BATCH, STEPS, DIM)
    assert to_np(layer.backward(tensor(np.ones_like(out)))).shape == x.shape


@pytest.mark.parametrize('cls', [RNN, GRU, LSTM])
def test_input_and_parameter_gradients_match_finite_differences(cls):
    layer = make(cls)
    rs    = np.random.RandomState(1)
    x     = rs.randn(BATCH, STEPS, DIM)
    w     = rs.randn(BATCH, STEPS, DIM)
    _, dx = loss_and_grads(layer, x, w)
    eps   = 1e-6

    for idx in [(0, 0, 0), (1, 2, 1), (0, 3, 2), (1, 1, 0)]:
        xp = x.copy(); xp[idx] += eps
        xm = x.copy(); xm[idx] -= eps
        num = (float(np.sum(to_np(layer.forward(tensor(xp), True)) * w)) - float(np.sum(to_np(layer.forward(tensor(xm), True)) * w))) / (2 * eps)
        assert abs(num - dx[idx]) < 1e-6

    loss_and_grads(layer, x, w)
    for p in layer.parameters():
        analytic = np.array(to_np(p.grad))
        original = p.value
        base     = np.array(to_np(original))
        for k in range(min(3, base.size)):
            old = base.reshape(-1)[k]
            moved = base.copy(); moved.reshape(-1)[k] = old + eps
            p.value = tensor(moved); up = float(np.sum(to_np(layer.forward(tensor(x), True)) * w))
            moved = base.copy(); moved.reshape(-1)[k] = old - eps
            p.value = tensor(moved); dn = float(np.sum(to_np(layer.forward(tensor(x), True)) * w))
            p.value = original
            assert abs((up - dn) / (2 * eps) - analytic.reshape(-1)[k]) < 1e-6


def test_rnn_truncation_limits_the_gradient_reach():
    layer = RNN(UNITS, bptt_truncate = 1)
    layer.weight_initializer = 'glorot_uniform'
    B.seed(2)
    layer.build((STEPS, DIM))
    x = np.random.RandomState(3).randn(BATCH, STEPS, DIM)
    g = np.zeros((BATCH, STEPS, DIM))
    g[:, STEPS - 1] = 1.
    layer.forward(tensor(x), True)
    dx = to_np(layer.backward(tensor(g)))
    assert np.all(dx[:, :STEPS - 2] == 0.)
    assert np.any(dx[:, STEPS - 2] != 0.)


@pytest.mark.parametrize('name', ['rnn.py', 'gru.py', 'lstm.py'])
def test_files_use_no_numpy_and_no_in_place_writes(name):
    tree = ast.parse(open(os.path.join(DIR, name)).read())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            assert 'numpy' not in ast.dump(node)
        assert not isinstance(node, ast.AugAssign)
        if isinstance(node, ast.Assign):
            assert not any(isinstance(t, ast.Subscript) for t in node.targets)
        if isinstance(node, ast.Attribute):
            assert node.attr != 'T'
