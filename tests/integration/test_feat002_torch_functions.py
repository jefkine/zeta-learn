# -*- coding: utf-8 -*-
"""Torch behaviour of sin, cos, erf, tril, cumsum, take_along_axis and argsort: tensors out, lists and numpy arrays in,
exception types, stable descending order and autograd. Expected values are hand-calculated."""

import math

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from ztlearn import backend as B


@pytest.fixture(autouse = True)
def _torch_backend():
    previous = B.get_backend()
    B.set_backend('torch')
    yield
    B.set_backend(previous)


def test_results_are_tensors_for_lists_and_numpy_arrays():
    assert isinstance(B.sin([0.0, 1.0]), torch.Tensor)
    assert isinstance(B.tril(np.ones((2, 2))), torch.Tensor)
    assert isinstance(B.cumsum([[1, 2], [3, 4]], axis = 0), torch.Tensor)
    assert isinstance(B.argsort([2, 1]), torch.Tensor)
    assert B.take_along_axis([[1, 2]], [[1]], axis = 1).tolist() == [[2]]


def test_bool_input_gives_float64():
    assert B.dtype(B.sin(torch.tensor([True]))) == 'float64'
    assert B.dtype(B.erf(torch.tensor([True]))) == 'float64'


def test_take_along_axis_negative_broadcast_and_errors():
    x = torch.tensor([[1, 2], [3, 4], [5, 6]])
    assert B.take_along_axis(x, torch.tensor([[-1, 0]]), axis = 1).tolist() == [[2, 1], [4, 3], [6, 5]]
    with pytest.raises(IndexError):
        B.take_along_axis(x, torch.tensor([[2]]), axis = 1)
    with pytest.raises(ValueError):
        B.take_along_axis(x, torch.tensor([0, 1]), axis = 1)
    with pytest.raises(ValueError):
        B.take_along_axis(x, torch.tensor([[0], [0]]), axis = 1)


def test_argsort_descending_is_stable_for_bool_int_float():
    for values in ([True, False, True, False], [2, 1, 2, 1], [2.0, 1.0, 2.0, 1.0]):
        assert B.argsort(torch.tensor(values), descending = True).tolist() == [0, 2, 1, 3]
        assert B.argsort(torch.tensor(values)).tolist() == [1, 3, 0, 2]


def test_axis_errors_are_index_errors():
    with pytest.raises(IndexError):
        B.cumsum(torch.ones(2, 2), axis = 2)
    with pytest.raises(IndexError):
        B.argsort(torch.ones(2, 2), axis = -3)


def test_autograd_gradients():
    x = torch.tensor([[0.3, -0.7], [1.1, 0.2]], dtype = torch.float64, requires_grad = True)
    (B.sum(B.sin(x)) + B.sum(B.erf(x))).backward()
    expected = np.cos(x.detach().numpy()) + 2 / math.sqrt(math.pi) * np.exp(-x.detach().numpy() ** 2)
    assert np.allclose(x.grad.numpy(), expected, atol = 1e-14)

    y = torch.ones(2, 3, dtype = torch.float64, requires_grad = True)
    B.sum(B.take_along_axis(y, torch.tensor([[1, 1], [0, 2]]), axis = 1)).backward()
    assert y.grad.tolist() == [[0.0, 2.0, 0.0], [1.0, 0.0, 1.0]]
