# -*- coding: utf-8 -*-
"""Unit tests of the torch backend module (functions, random, files, primitives) and of backend selection.
Expected values are hand-derived. The tests skip when torch cannot be imported."""

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from ztlearn import backend as B
from ztlearn.backend import torch_backend as TB


@pytest.fixture(autouse = True)
def _keep_numpy_backend():
    previous = B.get_backend()
    yield
    B.set_backend(previous)


def test_selection_switches_and_restores_the_backend():
    B.set_backend('torch')
    assert B.get_backend() == 'torch' and isinstance(B.zeros((2,)), torch.Tensor)
    B.set_backend('numpy')
    assert type(B.zeros((2,))) is np.ndarray


def test_unknown_backend_message_names_both_and_keeps_the_active_one():
    with pytest.raises(ValueError, match = 'numpy, torch'):
        B.set_backend('nope')
    assert B.get_backend() == 'numpy'


def test_import_failure_raises_import_error_naming_torch_and_keeps_the_backend(monkeypatch):
    import importlib

    def failing(name, *args, **kwargs):
        raise ModuleNotFoundError("No module named 'torch'", name = 'torch')

    monkeypatch.setattr(importlib, 'import_module', failing)
    with pytest.raises(ImportError, match = 'torch'):
        B.set_backend('torch')
    assert B.get_backend() == 'numpy'


def test_get_auto_engine_is_none_on_numpy_and_the_module_function_on_torch():
    assert B.get_auto_engine() is None
    B.set_backend('torch')
    assert B.get_auto_engine() is TB.auto_engine


def test_torch_backend_functions_are_not_wrapped_in_auto_mode():
    mode = B.get_differentiation()
    try:
        B.set_backend('torch')
        B.set_differentiation('auto')
        assert B.add is TB.add
    finally:
        B.set_differentiation(mode)


def test_integer_inputs_give_numpy_result_dtypes():
    ints = torch.tensor([1, 4, 9])
    assert TB.dtype(TB.sqrt(ints)) == 'float64' and TB.dtype(TB.divide(ints, ints)) == 'float64'
    assert TB.dtype(TB.mean(ints)) == 'float64' and TB.dtype(TB.square(ints)) == 'int64'
    assert TB.dtype(TB.asarray([1.5, 2.5])) == 'float64' and TB.dtype(TB.arange(0.0, 1.0, 0.5)) == 'float64'
    assert TB.dtype(TB.add(torch.ones(2, dtype = torch.int64), 2.5)) == 'float64'
    assert TB.dtype(TB.add(torch.ones(2, dtype = torch.float32), 2.5)) == 'float32'


def test_reductions_with_keepdims_and_negative_axes():
    x = torch.arange(6, dtype = torch.float64).reshape(2, 3)
    assert TB.shape(TB.sum(x, keepdims = True)) == (1, 1) and TB.sum(x).item() == 15.0
    assert TB.tolist(TB.sum(x, axis = -1)) == [3.0, 12.0]
    assert TB.tolist(TB.argmax(x, axis = 0)) == [1, 1, 1]
    assert TB.tolist(TB.ptp(x, axis = 1)) == [2.0, 2.0]


def test_pad_modes_values():
    x = torch.tensor([[1, 2], [3, 4]])
    assert TB.tolist(TB.pad(x, ((1, 0), (0, 1)))) == [[0, 0, 0], [1, 2, 0], [3, 4, 0]]
    assert TB.tolist(TB.pad(torch.tensor([1, 2, 3]), (2, 1), mode = 'reflect')) == [3, 2, 1, 2, 3, 2]
    assert TB.tolist(TB.pad(torch.tensor([1, 2, 3]), (1, 2), mode = 'edge')) == [1, 1, 2, 3, 3, 3]


def test_index_add_accumulates_repeated_indices_and_leaves_argument():
    x = torch.zeros(4)
    out = TB.index_add(x, torch.tensor([1, 1, 3]), torch.tensor([1.0, 2.0, 5.0]))
    assert out.tolist() == [0.0, 3.0, 0.0, 5.0] and x.tolist() == [0.0] * 4


def test_in_place_functions_return_the_written_tensor():
    x = torch.ones(3)
    assert TB.iadd(x, torch.full((3,), 2.0)) is x and x.tolist() == [3.0, 3.0, 3.0]
    scratch = torch.zeros(3)
    out = TB.iaddscaled(x, torch.ones(3), 0.5, scratch)
    assert out is x and x.tolist() == [3.5] * 3 and scratch.tolist() == [0.5] * 3


def test_generator_is_private_and_seed_repeats():
    torch.manual_seed(1)
    before = torch.random.get_rng_state().clone()
    TB.seed(7)
    a = TB.normal(size = (5,))
    TB.seed(7)
    assert torch.equal(a, TB.normal(size = (5,)))
    assert torch.equal(torch.random.get_rng_state(), before)


def test_seed_rejects_bad_arguments():
    for bad, error in ((-1, ValueError), (True, TypeError), (1.5, TypeError), ('a', TypeError)):
        with pytest.raises(error):
            TB.seed(bad)


def test_random_state_with_seed_matches_numpy_legacy_generator():
    expected = np.random.RandomState(3).permutation(10)
    assert TB.random_state(3).permutation(10).tolist() == expected.tolist()


def test_files_round_trip_and_reject_pickles(tmp_path):
    path = str(tmp_path / 'a.npz')
    TB.save_arrays(path, {'w': torch.tensor([1.5, 2.5], dtype = torch.float32), 'b': torch.tensor([True, False])})
    loaded = TB.load_arrays(path)
    assert loaded['w'].dtype == torch.float32 and loaded['b'].dtype == torch.bool and loaded['w'].tolist() == [1.5, 2.5]

    bad = str(tmp_path / 'o.npz')
    with open(bad, 'wb') as handle:
        np.savez(handle, a = np.array([{'k': 1}], dtype = object))
    with pytest.raises(ValueError):
        TB.load_arrays(bad)


def test_max_pool_gradient_goes_to_the_first_maximum_and_cache_is_independent():
    x = torch.tensor([[[[1.0, 1.0], [0.0, 1.0]]]])
    out, cache = TB.max_pool2d_forward(x, (2, 2), (2, 2), 'valid')
    x.fill_(-5.0)
    dx = TB.max_pool2d_backward(torch.full((1, 1, 1, 1), 3.0), cache)
    assert dx.reshape(-1).tolist() == [3.0, 0.0, 0.0, 0.0]


def test_conv2d_known_values():
    x       = torch.arange(9, dtype = torch.float64).reshape(1, 1, 3, 3)
    weights = torch.ones((1, 1, 2, 2), dtype = torch.float64)
    bias    = torch.zeros((1, 1), dtype = torch.float64)
    out, cache = TB.conv2d_forward(x, weights, bias, (1, 1), 'valid')
    assert out.reshape(-1).tolist() == [8.0, 12.0, 20.0, 24.0]
    dx, dw, db = TB.conv2d_backward(torch.ones_like(out), cache)
    assert db.reshape(-1).tolist() == [4.0]
    assert dw.reshape(-1).tolist() == [8.0, 12.0, 20.0, 24.0]
    assert dx.reshape(-1).tolist() == [1.0, 2.0, 1.0, 2.0, 4.0, 2.0, 1.0, 2.0, 1.0]


def test_embedding_backward_sums_repeated_rows():
    grad = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    out  = TB.embedding_backward(grad, torch.tensor([2, 0, 2]), 3)
    assert out.tolist() == [[3.0, 4.0], [0.0, 0.0], [6.0, 8.0]]
