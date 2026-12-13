# -*- coding: utf-8 -*-
"""Unit tests of the torch engine, the tape guard and first-maximum routing under autograd (skip without torch)."""

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from ztlearn import backend as B
from ztlearn import autodiff
from ztlearn.backend import torch_backend as TB
from ztlearn.backend.torch_engine import TorchEngine


@pytest.fixture(autouse = True)
def _restore():
    backend, mode, floatx = B.get_backend(), B.get_differentiation(), B.floatx()
    yield
    B.set_backend(backend)
    B.set_floatx(floatx)
    B.set_differentiation(mode)


def test_autograd_through_max_pool_sends_a_tie_to_the_first_maximum():
    x = torch.ones((1, 1, 2, 2), dtype = torch.float64, requires_grad = True)
    out, _ = TB.max_pool2d_forward(x, (2, 2), (2, 2), 'valid')
    out.sum().backward()
    assert x.grad.reshape(-1).tolist() == [1.0, 0.0, 0.0, 0.0]


def test_autograd_through_max_pool_matches_the_manual_backward():
    rng  = np.random.RandomState(0)
    data = np.round(rng.rand(2, 2, 4, 4) * 3)  # many ties
    x    = torch.tensor(data, requires_grad = True)
    out, cache = TB.max_pool2d_forward(x, (2, 2), (2, 2), 'valid')
    weight = torch.tensor(rng.rand(*out.shape))
    (out * weight).sum().backward()
    manual = TB.max_pool2d_backward(weight, cache)
    assert np.array_equal(x.grad.numpy(), manual.numpy())


def test_tape_raises_runtime_error_on_a_backend_with_its_own_engine():
    B.set_backend('torch')
    with pytest.raises(RuntimeError, match = 'tape is not used'):
        with autodiff.record():
            pass
    with pytest.raises(RuntimeError, match = 'tape is not used'):
        autodiff.gradient(lambda a: a)


def test_engine_gradient_of_a_one_layer_model_and_cleanup():
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense
    B.set_backend('torch')
    B.set_floatx('float64')
    B.set_differentiation('auto')
    model = Sequential(init_method = 'he_uniform')
    model.add(Dense(2, input_shape = (3,)))
    model.compile(loss = 'mean_squared_error', optimizer = 'sgd')
    x = B.asarray([[1., 2., 3.]], dtype = 'float64')
    y = B.asarray([[0., 1.]], dtype = 'float64')
    engine     = TorchEngine()
    loss, acc  = engine.gradients(model, model.objective, x, y)
    weights    = model.parameters()[0]
    prediction = B.to_numpy(x) @ B.to_numpy(weights.value) + B.to_numpy(model.parameters()[1].value)
    residual   = prediction - B.to_numpy(y)
    # mse = mean(residual ** 2) over 2 outputs: d/dW = x^T (2 residual / 2)
    assert np.isfinite(loss) and acc == acc
    assert np.allclose(B.to_numpy(weights.grad), B.to_numpy(x).T @ residual, rtol = 1e-9)
    assert not weights.value.requires_grad and not weights.grad.requires_grad
    engine.release(model)
    engine.release(model)
