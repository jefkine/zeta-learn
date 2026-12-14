import numpy as np
import pytest

torch = pytest.importorskip('torch')

from ztlearn import backend as B
from ztlearn.activations import ActivationFunction
from ztlearn.dl.models import Sequential
from ztlearn.dl.layers import Dense, Residual, LayerNormalization, RMSNorm


@pytest.fixture(autouse = True)
def restore_backend():
    previous = (B.get_backend(), B.floatx(), B.get_differentiation())
    yield
    B.set_backend(previous[0]); B.set_floatx(previous[1]); B.set_differentiation(previous[2])


def grads_for(backend_name, mode):
    B.set_backend(backend_name)
    B.set_floatx('float64')
    B.set_differentiation(mode)
    B.seed(5)
    model = Sequential()
    model.add(Dense(6, input_shape = (6,)))
    model.add(Residual(LayerNormalization(), Dense(6, activation = 'gelu'), RMSNorm(), Dense(6, activation = 'silu')))
    model.add(Dense(2, activation = 'softmax'))
    model.compile(loss = 'categorical_crossentropy', optimizer = 'sgd')
    rng = np.random.RandomState(6)
    for parameter in model.parameters():
        parameter.value = B.asarray(rng.uniform(-1, 1, tuple(B.shape(parameter.value))) * 0.5, dtype = 'float64')
    x, y = rng.randn(5, 6), np.eye(2)[rng.randint(0, 2, 5)]
    engine = __import__('ztlearn.differentiation', fromlist = ['get_engine']).get_engine()
    engine.gradients(model, model.objective, B.asarray(x, dtype = 'float64'), B.asarray(y, dtype = 'float64'))
    return {p.name: B.to_numpy(p.grad) for p in model.parameters()}


def test_torch_manual_and_auto_agree_with_numpy_manual():
    reference = grads_for('numpy', 'manual')
    for mode in ('manual', 'auto'):
        got = grads_for('torch', mode)
        assert list(got) == list(reference)
        for name in reference:
            assert np.allclose(got[name], reference[name], rtol = 1e-8, atol = 1e-10), (mode, name)


@pytest.mark.parametrize('name', ['gelu', 'silu'])
def test_torch_autograd_matches_hand_written_derivative(name):
    B.set_backend('torch')
    B.set_floatx('float64')
    x = torch.linspace(-5, 5, 101, dtype = torch.float64, requires_grad = True)
    f = ActivationFunction(name)
    f.forward(x).sum().backward()
    assert np.allclose(x.grad.numpy(), B.to_numpy(f.activation_func.derivative(x.detach())), atol = 1e-9)
