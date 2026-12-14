# -*- coding: utf-8 -*-
"""SparseCategoricalCrossEntropy on the torch backend: values against numpy-computed references, torch.autograd,
and the label forms."""

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from ztlearn import backend as B
from ztlearn.objectives import ObjectiveFunction


@pytest.fixture(autouse = True)
def _torch_backend():
    previous = B.get_backend()
    B.set_backend('torch')
    try:
        yield
    finally:
        B.set_backend(previous)


def reference(z, y):
    z = z - z.max(axis = -1, keepdims = True)
    p = np.exp(z) / np.exp(z).sum(axis = -1, keepdims = True)
    n = z.shape[0]
    loss = -np.log(np.take_along_axis(p, y[..., None], axis = -1)[..., 0]).sum() / n
    grad = (p - np.eye(z.shape[-1])[y]) / n
    return loss, grad


@pytest.mark.parametrize('shape', [(4, 5), (3, 6, 5)])
def test_values_and_gradient_match_numpy_reference(shape):
    rng = np.random.RandomState(3)
    z   = rng.randn(*shape)
    y   = rng.randint(0, shape[-1], size = shape[:-1])
    loss, grad = reference(z, y)

    objective = ObjectiveFunction('scce')
    zt        = torch.tensor(z, dtype = torch.float64)
    for labels in (torch.tensor(y), y, y.tolist(), y.astype(np.float64)):
        assert abs(float(objective.forward(zt, labels)) - loss) < 1e-12
        assert np.allclose(B.to_numpy(objective.backward(zt, labels)), grad, atol = 1e-12)

    zt = torch.tensor(z, dtype = torch.float64, requires_grad = True)
    objective.forward(zt, y).backward()
    assert np.allclose(zt.grad.numpy(), grad, atol = 1e-9)


def test_errors_on_torch():
    objective = ObjectiveFunction('scce')
    zt        = torch.zeros((2, 3), dtype = torch.float64)
    with pytest.raises(IndexError):
        objective.forward(zt, [-1, 0])
    with pytest.raises(ValueError):
        objective.forward(zt, [[0], [1]])
    with pytest.raises(ValueError):
        objective.accuracy(torch.zeros(3, dtype = torch.float64), [0])
