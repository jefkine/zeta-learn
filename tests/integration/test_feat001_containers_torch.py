import numpy as np
import pytest

torch = pytest.importorskip('torch')

from ztlearn import backend as B
from ztlearn.dl.models import Sequential
from ztlearn.dl.layers import Dense, Residual, BatchNormalization


def grads_for(backend_name, mode):
    B.set_backend(backend_name)
    B.set_floatx('float64')
    B.set_differentiation(mode)
    B.seed(5)
    model = Sequential()
    model.add(Dense(4, input_shape = (4,)))
    model.add(Residual(Dense(4, activation = 'relu'), BatchNormalization(), Dense(4)))
    model.add(Dense(2, activation = 'softmax'))
    model.compile(loss = 'categorical_crossentropy', optimizer = 'sgd')
    rng = np.random.RandomState(6)
    for parameter in model.parameters():
        parameter.value = B.asarray(rng.uniform(-1, 1, tuple(B.shape(parameter.value))) * 0.5, dtype = 'float64')
    x, y = rng.randn(6, 4), np.eye(2)[rng.randint(0, 2, 6)]
    engine = __import__('ztlearn.differentiation', fromlist = ['get_engine']).get_engine()
    engine.gradients(model, model.objective, B.asarray(x, dtype = 'float64'), B.asarray(y, dtype = 'float64'))
    return {p.name: B.to_numpy(p.grad) for p in model.parameters()}, model


@pytest.fixture(autouse = True)
def restore_backend():
    previous = (B.get_backend(), B.floatx(), B.get_differentiation())
    yield
    B.set_backend(previous[0]); B.set_floatx(previous[1]); B.set_differentiation(previous[2])


def test_torch_auto_and_manual_agree_with_numpy_manual_on_nested_layers():
    reference, _ = grads_for('numpy', 'manual')
    for mode in ('manual', 'auto'):
        got, _ = grads_for('torch', mode)
        assert list(got) == list(reference)
        for name in reference:
            assert np.allclose(got[name], reference[name], rtol = 1e-9, atol = 1e-12), (mode, name)


def test_torch_release_clears_graph_state_of_nested_layers():
    _, model = grads_for('torch', 'auto')
    engine = __import__('ztlearn.differentiation', fromlist = ['get_engine']).get_engine()
    engine.release(model)
    for layer in model.all_layers():
        for value in vars(layer).values():
            if isinstance(value, torch.Tensor):
                assert not value.requires_grad and value.grad_fn is None
