# -*- coding: utf-8 -*-
"""REFAC-007 acceptance tests AC-07 and AC-08: a backend-supplied engine, and the trainer using only the engine."""

import importlib

import numpy as np
import pytest

import a7common as common


class RecordingEngine:
    """ the test engine of the spec: gradients set every trainable grad to ones and return (1.5, 0.25) """

    def __init__(self, fail = None):
        self.gradient_calls = []
        self.release_calls  = []
        self.order          = []
        self.fail           = fail

    def gradients(self, model, objective, batch_data, batch_label):
        self.gradient_calls.append((model, objective, batch_data, batch_label))
        self.order.append('gradients')
        if self.fail is not None:
            raise self.fail
        for p in model.parameters():
            if p.trainable:
                p.grad = np.ones_like(p.value)
        return 1.5, 0.25

    def release(self, model):
        self.release_calls.append(model)
        self.order.append('release')


def backend_module():
    from ztlearn import backend as B
    return importlib.import_module('ztlearn.backend.numpy_backend')


@pytest.fixture
def supplied(monkeypatch):
    """ set auto_engine on the active backend module; returns the engine that it hands out """
    engine = RecordingEngine()
    monkeypatch.setattr(backend_module(), 'auto_engine', lambda: engine, raising = False)
    return engine


# ------------------------------------------------------------------ AC-07

def test_ac07_numpy_backend_defines_no_auto_engine():
    """AC-07: the numpy backend module has no auto_engine attribute of its own."""
    module = backend_module()
    assert not hasattr(module, 'auto_engine')
    assert 'auto_engine' not in vars(module)
    assert 'auto_engine' not in module.__all__


def test_ac07_without_auto_engine_auto_mode_gives_the_tape_engine():
    """AC-07 / 4.2: with no auto_engine on the backend, auto mode gives a TapeEngine."""
    from ztlearn import differentiation as d
    common.set_mode('auto')
    assert isinstance(d.get_engine(), d.TapeEngine)


def test_ac07_backend_engine_is_used_in_auto_mode_only(supplied):
    """AC-07: with auto_engine set on the backend module, auto mode returns that function's result and manual mode a
    ManualEngine."""
    from ztlearn import differentiation as d
    common.set_mode('auto')
    assert d.get_engine() is supplied
    common.set_mode('manual')
    assert isinstance(d.get_engine(), d.ManualEngine)
    common.set_mode('auto')
    assert d.get_engine() is supplied


def test_ac07_auto_engine_is_called_at_each_get_engine(monkeypatch):
    """AC-07 / 4.2: get_engine reads the backend's auto_engine function (a function returning an engine) when called."""
    from ztlearn import differentiation as d
    first, second = RecordingEngine(), RecordingEngine()
    module        = backend_module()
    common.set_mode('auto')
    monkeypatch.setattr(module, 'auto_engine', lambda: first, raising = False)
    assert d.get_engine() is first
    monkeypatch.setattr(module, 'auto_engine', lambda: second, raising = False)
    assert d.get_engine() is second


def test_ac07_auto_engine_is_not_reachable_as_a_backend_attribute(supplied):
    """AC-07: B.auto_engine raises AttributeError, in either mode, even when the module defines it."""
    from ztlearn import backend as B
    for mode in ('manual', 'auto'):
        common.set_mode(mode)
        with pytest.raises(AttributeError):
            B.auto_engine
        assert not hasattr(B, 'auto_engine')


# ------------------------------------------------------------------ AC-08

def sgd_model(kind = 'mlp'):
    from ztlearn.optimizers import register_opt
    model = common.fresh(kind, 'auto', compile_model = False)
    model.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = 'sgd', lr = 0.5))
    return model


def batch_inputs(kind = 'mlp'):
    x, y = common.make_data(kind)
    return x[:4], y[:4]


def test_ac08_trainer_uses_only_the_engine(f64, supplied):
    """AC-08: train_on_batch returns the engine's (1.5, 0.25), every trainable value drops by exactly 0.5 (sgd lr 0.5),
    gradients was called once with (model, model.objective, data, label) in floatx, release(model) once after the step,
    every grad is None afterwards."""
    from ztlearn import backend as B
    model  = sgd_model()
    before = common.param_values(model)
    x, y   = batch_inputs()
    seen   = {}
    real   = model.optimizer.step

    def step(parameters, epoch_num = 0):
        seen['released_before_step'] = len(supplied.release_calls)
        return real(parameters, epoch_num)

    model.optimizer.step = step
    result = model.train_on_batch(x, y, epoch_num = 1, batch_num = 0, batch_size = 4)

    assert result == (1.5, 0.25)
    assert all(isinstance(v, float) for v in result)
    n = 0
    for p in model.parameters():
        if p.trainable:
            n += 1
            assert np.array_equal(p.value, before[p.name] - 0.5), p.name
        else:
            assert np.array_equal(p.value, before[p.name]), p.name
    assert n > 0
    assert len(supplied.gradient_calls) == 1
    m, objective, data, label = supplied.gradient_calls[0]
    assert m is model and objective is model.objective
    assert data.dtype == np.dtype(B.floatx()) and label.dtype == np.dtype(B.floatx())
    assert np.array_equal(data, x) and np.array_equal(label, y)
    assert len(supplied.release_calls) == 1 and supplied.release_calls[0] is model
    assert supplied.order == ['gradients', 'release']
    assert seen['released_before_step'] == 0
    assert all(p.grad is None for p in model.parameters())


def test_ac08_float32_batch_is_converted_to_floatx(supplied):
    """AC-08: data and label given as float64 arrays (and lists) reach the engine as floatx (float32) arrays."""
    from ztlearn import backend as B
    model = sgd_model()
    x, y  = batch_inputs()
    model.train_on_batch(x.astype(np.float64), y.tolist(), epoch_num = 1, batch_num = 0, batch_size = 4)
    _, _, data, label = supplied.gradient_calls[0]
    assert data.dtype == np.dtype(B.floatx()) == np.dtype('float32')
    assert label.dtype == np.dtype('float32')


@pytest.mark.parametrize('error', [RuntimeError('engine failed'), ValueError('bad batch')])
def test_ac08_engine_failure_propagates_and_release_still_runs(f64, monkeypatch, error):
    """AC-08: when the engine's gradients raises, the exception propagates, release was called exactly once and every grad
    is None."""
    engine = RecordingEngine(fail = error)
    monkeypatch.setattr(backend_module(), 'auto_engine', lambda: engine, raising = False)
    model  = sgd_model()
    before = common.param_values(model)
    x, y   = batch_inputs()
    with pytest.raises(type(error)) as info:
        model.train_on_batch(x, y, epoch_num = 1, batch_num = 0, batch_size = 4)
    assert info.value is error
    assert len(engine.release_calls) == 1 and engine.release_calls[0] is model
    assert all(p.grad is None for p in model.parameters())
    for name, value in common.param_values(model).items():
        assert np.array_equal(value, before[name]), name


def test_ac08_release_runs_when_the_optimizer_step_raises(f64, supplied):
    """4.1 / 4.3: release is called once after every batch, also when the optimizer step raised; grads are cleared."""
    model = sgd_model()
    x, y  = batch_inputs()

    def step(parameters, epoch_num = 0):
        raise RuntimeError('step failed')

    model.optimizer.step = step
    with pytest.raises(RuntimeError, match = 'step failed'):
        model.train_on_batch(x, y, epoch_num = 1, batch_num = 0, batch_size = 4)
    assert len(supplied.release_calls) == 1
    assert all(p.grad is None for p in model.parameters())


def test_ac08_release_is_called_once_per_batch(f64, supplied):
    """4.3: three batches give three gradients calls and three release calls, in alternation."""
    model = sgd_model()
    x, y  = batch_inputs()
    for i in range(3):
        model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = 4)
    assert supplied.order == ['gradients', 'release'] * 3


def test_ac08_manual_mode_does_not_use_the_backend_engine(f64, supplied):
    """4.2 / 4.3: in manual mode the trainer's engine is the ManualEngine, not the backend's."""
    from ztlearn.optimizers import register_opt
    common.set_mode('manual')
    model = common.fresh('mlp', 'manual', compile_model = False)
    model.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = 'sgd', lr = 0.5))
    x, y = batch_inputs()
    loss, acc = model.train_on_batch(x, y, epoch_num = 1, batch_num = 0, batch_size = 4)
    assert (loss, acc) != (1.5, 0.25)
    assert supplied.gradient_calls == [] and supplied.release_calls == []
