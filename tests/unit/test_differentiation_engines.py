import gc

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn import autodiff
from ztlearn import differentiation
from ztlearn.differentiation import get_engine, ManualEngine, TapeEngine
from ztlearn.dl.models import Sequential
from ztlearn.dl.layers import Dense
from ztlearn.optimizers import register_opt


@pytest.fixture(autouse = True)
def restore_state():
    mode, dtype = B.get_differentiation(), B.floatx()
    yield
    B.set_differentiation(mode)
    B.set_floatx(dtype)


def make_model():
    B.seed(3)
    model = Sequential(init_method = 'he_uniform')
    model.add(Dense(5, activation = 'tanh', input_shape = (4,)))
    model.add(Dense(3, activation = 'softmax'))
    model.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = 'sgd', lr = 0.1))
    return model


def batch():
    rng = np.random.RandomState(0)
    return rng.randn(6, 4), np.eye(3)[rng.randint(0, 3, 6)]


def test_exports():
    assert differentiation.__all__ == ['get_engine', 'ManualEngine', 'TapeEngine']


@pytest.mark.usefixtures('numpy_only')
def test_get_engine_follows_the_mode():
    B.set_differentiation('manual')
    assert isinstance(get_engine(), ManualEngine)
    B.set_differentiation('auto')
    assert isinstance(get_engine(), TapeEngine)
    B.set_differentiation('manual')
    assert isinstance(get_engine(), ManualEngine)


@pytest.mark.usefixtures('numpy_only')
def test_backend_supplied_engine(monkeypatch):
    import ztlearn.backend.numpy_backend as module
    marker = object()
    monkeypatch.setattr(module, 'auto_engine', lambda: marker, raising = False)
    B.set_differentiation('auto')
    assert get_engine() is marker
    B.set_differentiation('manual')
    assert isinstance(get_engine(), ManualEngine)
    with pytest.raises(AttributeError):
        B.auto_engine


def test_manual_engine_gradients_match_layer_backward():
    x, y   = batch()
    model  = make_model()
    twin   = make_model()
    B.seed(5)
    loss, acc = ManualEngine().gradients(model, model.objective, B.asarray(x), B.asarray(y))
    B.seed(5)
    predictions = twin.forward(B.asarray(x), True)
    twin.backward(twin.objective.backward(predictions, B.asarray(y)))

    assert isinstance(loss, float) and isinstance(acc, float)
    assert loss == float(B.mean(twin.objective.forward(predictions, B.asarray(y))))
    for p, q in zip(model.parameters(), twin.parameters()):
        assert np.array_equal(B.to_numpy(p.grad), B.to_numpy(q.grad))


@pytest.mark.usefixtures('numpy_only')
def test_tape_engine_agrees_with_manual_engine_and_cleans_up():
    x, y  = batch()
    model = make_model()
    twin  = make_model()
    B.set_differentiation('auto')

    before = [p.value for p in model.parameters()]
    loss, acc = TapeEngine().gradients(model, model.objective, x, y)
    expected  = ManualEngine().gradients(twin, twin.objective, x, y)

    assert (loss, acc) == expected
    for p, v, q in zip(model.parameters(), before, twin.parameters()):
        assert p.value is v
        assert type(p.grad) is np.ndarray and p.grad.shape == p.value.shape and p.grad.dtype == p.value.dtype
        assert np.allclose(p.grad, q.grad, rtol = 1e-9, atol = 1e-12)

    engine = TapeEngine()
    engine.release(model)
    engine.release(model)
    gc.collect()
    assert not [o for o in gc.get_objects() if isinstance(o, autodiff.Variable)]


@pytest.mark.usefixtures('numpy_only')
def test_tape_engine_needs_auto_mode():
    x, y  = batch()
    model = make_model()
    B.set_differentiation('manual')
    with pytest.raises(RuntimeError):
        TapeEngine().gradients(model, model.objective, x, y)


def test_release_without_gradients():
    model = make_model()
    ManualEngine().release(model)
    TapeEngine().release(model)


def test_manual_engine_runs_in_auto_mode():
    x, y  = batch()
    model = make_model()
    B.set_differentiation('auto')
    ManualEngine().gradients(model, model.objective, B.asarray(x), B.asarray(y))
    assert all(p.grad is not None for p in model.parameters())


@pytest.mark.usefixtures('numpy_only')
def test_trainer_uses_only_the_engine(monkeypatch):
    import ztlearn.backend.numpy_backend as module

    calls = []

    class Fake:
        def gradients(self, model, objective, data, label):
            calls.append(('gradients', model, objective, data, label))
            for p in model.parameters():
                p.grad = B.ones_like(p.value)
            return 1.5, 0.25

        def release(self, model):
            calls.append(('release', model))

    monkeypatch.setattr(module, 'auto_engine', lambda: Fake(), raising = False)
    B.set_differentiation('auto')
    x, y   = batch()
    model  = make_model()
    before = [np.array(p.value) for p in model.parameters()]

    assert model.train_on_batch(x, y) == (1.5, 0.25)
    assert [c[0] for c in calls] == ['gradients', 'release']
    assert calls[0][1] is model and calls[0][2] is model.objective
    for p, v in zip(model.parameters(), before):
        assert np.allclose(p.value, v - 0.1) and p.grad is None
