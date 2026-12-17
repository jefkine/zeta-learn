# -*- coding: utf-8 -*-

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from ztlearn import backend as B
from ztlearn.dl.layers import TransformerBlock


def run(backend_name, mode):
    B.set_backend(backend_name)
    B.set_floatx('float64')
    B.set_differentiation(mode)
    B.seed(7)
    block = TransformerBlock(2, causal = True, rotary = True)
    block.build((5, 8))
    rng = np.random.RandomState(8)
    for parameter in block.parameters():
        parameter.value = B.asarray(rng.uniform(-0.5, 0.5, tuple(B.shape(parameter.value))), dtype = 'float64')
    x = B.asarray(rng.randn(2, 5, 8), dtype = 'float64')
    g = B.asarray(rng.randn(2, 5, 8), dtype = 'float64')
    out  = B.to_numpy(block.forward(x))
    grad = B.to_numpy(block.backward(g))
    return out, grad


def test_rotary_block_agrees_between_backends():
    try:
        numpy_out, numpy_grad = run('numpy', 'manual')
        torch_out, torch_grad = run('torch', 'manual')
    finally:
        B.set_backend('numpy')
        B.set_differentiation('manual')
    assert np.allclose(numpy_out, torch_out, atol = 1e-8)
    assert np.allclose(numpy_grad, torch_grad, atol = 1e-8)
