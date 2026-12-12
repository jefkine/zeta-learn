import gc
import numpy as np
import pytest
from ztlearn import backend as B
from ztlearn import autodiff
from ztlearn.dl.models import Sequential
from ztlearn.dl.layers import Dense, Dropout
from ztlearn.differentiation import get_engine, TapeEngine, ManualEngine


@pytest.fixture(autouse=True)
def restore():
    mode, fx = B.get_differentiation(), B.floatx()
    yield
    B.set_differentiation(mode); B.set_floatx(fx)


def build():
    B.seed(3)
    m = Sequential(init_method='he_uniform')
    m.add(Dense(6, activation='relu', input_shape=(4,)))
    m.add(Dropout(0.3))
    m.add(Dense(3, activation='softmax'))
    m.compile(loss='categorical_crossentropy', optimizer='adam')
    return m


def data():
    r = np.random.RandomState(0)
    x = r.randn(8, 4); y = np.eye(3)[r.randint(0, 3, 8)]
    return x, y


def test_tape_release_after_failing_forward_in_trainer():
    B.set_differentiation('auto')
    m = build(); x, y = data()
    def boom(*a, **k): raise ValueError('x')
    m.layers[2].forward = boom
    with pytest.raises(ValueError):
        m.train_on_batch(x, y)
    gc.collect()
    assert not any(isinstance(o, autodiff.Variable) for o in gc.get_objects())
    for p in m.parameters():
        assert not isinstance(p.value, autodiff.Variable) and p.grad is None
    del m.layers[2].forward
    m.train_on_batch(x, y)


def test_modes_match_after_several_batches_float32():
    B.set_floatx('float32')
    out = {}
    for mode in ('manual', 'auto'):
        B.set_differentiation(mode)
        m = build(); x, y = data(); B.seed(5)
        out[mode] = [m.train_on_batch(x, y)[0] for _ in range(4)]
    np.testing.assert_allclose(out['manual'], out['auto'], rtol=1e-4)


def test_manual_engine_in_auto_mode_no_variables():
    B.set_differentiation('auto')
    m = build(); x, y = data()
    ManualEngine().gradients(m, m.objective, B.asarray(x, dtype=B.floatx()), B.asarray(y, dtype=B.floatx()))
    gc.collect()
    assert not any(isinstance(o, autodiff.Variable) for o in gc.get_objects())


def test_get_engine_follows_mode_flip():
    B.set_differentiation('auto'); assert isinstance(get_engine(), TapeEngine)
    B.set_differentiation('manual'); assert isinstance(get_engine(), ManualEngine)
