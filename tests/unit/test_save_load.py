# -*- coding: utf-8 -*-
"""Unit tests of REFAC-005: backend file functions, layer buffers, optimizer state, weight files."""

import os

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.dl.models import Sequential
from ztlearn.dl.layers import Dense, BatchNormalization, Flatten
from ztlearn.optimizers import OptimizationFunction, Adam, SGD


def small_model(prefix = ''):
    B.seed(1)
    model = Sequential(layer_prefix = prefix)
    model.add(Dense(4, input_shape = (3,)))
    model.add(BatchNormalization())
    model.add(Dense(2))
    model.compile(loss = 'categorical_crossentropy', optimizer = 'adam')
    return model


def test_arrays_round_trip(tmp_path):
    path   = str(tmp_path / 'a.bin')
    arrays = {'x/y': np.arange(6, dtype = 'float32').reshape(2, 3), 'n': np.array(3), 's': np.array('Adam')}
    B.save_arrays(path, arrays)
    loaded = B.load_arrays(path)
    assert sorted(loaded) == sorted(arrays)
    assert B.dtype(loaded['x/y']) == 'float32' and np.array_equal(B.to_numpy(loaded['x/y']), arrays['x/y'])
    assert str(loaded['s']) == 'Adam'


def test_save_arrays_rejects_object_array(tmp_path):
    with pytest.raises(ValueError):
        B.save_arrays(str(tmp_path / 'a.npz'), {'o': np.array([{}], dtype = object)})


def test_load_arrays_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        B.load_arrays(str(tmp_path / 'missing.npz'))
    bad = tmp_path / 'text.npz'
    bad.write_text('hello')
    with pytest.raises(ValueError):
        B.load_arrays(str(bad))
    obj = tmp_path / 'obj.npz'
    with open(str(obj), 'wb') as f:
        np.savez(f, o = np.array([{}], dtype = object))
    with pytest.raises(ValueError):
        B.load_arrays(str(obj))


def test_layer_default_buffers_and_unknown_name():
    layer = Flatten()
    assert layer.buffers() == {}
    layer.load_buffers({})
    with pytest.raises(ValueError):
        layer.load_buffers({'nope': np.zeros(1)})


def test_batchnorm_buffers_load():
    layer = BatchNormalization()
    layer.build((3,))
    assert layer.buffers() == {'running_mean': None, 'running_var': None}
    layer.load_buffers({'running_mean': np.ones(3)})
    assert layer.running_var is None and np.array_equal(layer.running_mean, np.ones(3))


def test_optimizer_state_dict_round_trip():
    from ztlearn.parameter import Parameter
    opt = Adam(lr = 0.1)
    assert opt.state_dict() == {'optimizer': 'Adam', 'parameters': {}}
    p = Parameter(B.ones((2, 2)), 'p/w')
    for _ in range(2):
        p.grad = B.ones((2, 2))
        opt.step([p])
    state = opt.state_dict()
    assert state['parameters']['p/w']['t'] == 2 and set(state['parameters']['p/w']['state']) == {'m', 'v'}
    other = Adam(lr = 0.1)
    other.load_state_dict(state)
    assert other.state_dict()['parameters']['p/w']['t'] == 2
    q = Parameter(B.copy(p.value), 'p/w')
    p.grad = q.grad = B.ones((2, 2))
    opt.step([p]); other.step([q])
    assert np.array_equal(B.to_numpy(p.value), B.to_numpy(q.value))


def test_load_state_dict_rejects_bad_input():
    opt = SGD()
    for state in ({'optimizer': 'Adam', 'parameters': {}},
                  {'optimizer': 'SGD', 'parameters': {'a': {'t': True, 'state': {}}}},
                  {'optimizer': 'SGD', 'parameters': {'a': {'t': -1, 'state': {}}}},
                  {'optimizer': 'SGD', 'parameters': {'a': {'t': 1, 'state': {'m': np.zeros(1)}}}}):
        with pytest.raises(ValueError):
            opt.load_state_dict(state)


def test_save_load_round_trip_and_path(tmp_path):
    model = small_model()
    model.forward(B.asarray(np.random.RandomState(0).randn(5, 3)), True)
    written = model.save_weights(str(tmp_path / 'w'))
    assert written.endswith('.npz') and os.path.exists(written)
    other = small_model()
    B.seed(9)
    other.layers[0].weights.value = other.layers[0].weights.value * 0 + 5
    other.load_weights(written)
    for a, b in zip(model.parameters(), other.parameters()):
        assert np.array_equal(B.to_numpy(a.value), B.to_numpy(b.value)) and not np.shares_memory(B.to_numpy(a.value), B.to_numpy(b.value))
    assert np.array_equal(B.to_numpy(model.layers[1].running_mean), B.to_numpy(other.layers[1].running_mean))


def test_load_mismatch_changes_nothing(tmp_path):
    path  = model_path = small_model().save_weights(str(tmp_path / 'w'))
    other = Sequential()
    other.add(Dense(5, input_shape = (3,)))
    other.add(BatchNormalization())
    other.add(Dense(2))
    before = [B.to_numpy(B.copy(p.value)) for p in other.parameters()]
    with pytest.raises(ValueError):
        other.load_weights(path)
    assert all(np.array_equal(a, B.to_numpy(p.value)) for a, p in zip(before, other.parameters()))


def test_optimizer_flag_needs_compiled_model(tmp_path):
    model = Sequential()
    model.add(Dense(2, input_shape = (3,)))
    with pytest.raises(RuntimeError):
        model.save_weights(str(tmp_path / 'w'), optimizer = True)
    with pytest.raises(RuntimeError):
        model.load_weights(str(tmp_path / 'w'), optimizer = True)


def test_save_empty_model_raises(tmp_path):
    with pytest.raises(ValueError):
        Sequential().save_weights(str(tmp_path / 'w'))
