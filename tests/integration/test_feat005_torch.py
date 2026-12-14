import numpy as np
import pytest

torch = pytest.importorskip('torch')

from ztlearn import backend as B
from ztlearn.differentiation import get_engine
from ztlearn.dl.models import Sequential
from ztlearn.dl.layers import Dense, Attention, MultiHeadAttention


@pytest.fixture(autouse = True)
def restore_backend():
    previous = (B.get_backend(), B.floatx(), B.get_differentiation())
    yield
    B.set_backend(previous[0]); B.set_floatx(previous[1]); B.set_differentiation(previous[2])


def run(backend_name, mode, make_layer, causal):
    B.set_backend(backend_name)
    B.set_floatx('float64')
    B.set_differentiation(mode)
    B.seed(3)
    model = Sequential()
    model.add(Dense(4, input_shape = (5, 4)))
    model.add(make_layer(causal))
    model.add(Dense(2))
    model.compile(loss = 'mean_squared_error', optimizer = 'sgd')
    rng = np.random.RandomState(8)
    for parameter in model.parameters():
        parameter.value = B.asarray(rng.uniform(-1, 1, tuple(B.shape(parameter.value))) * 0.5, dtype = 'float64')
    x, y = rng.randn(3, 5, 4), rng.randn(3, 5, 2)
    get_engine().gradients(model, model.objective, B.asarray(x, dtype = 'float64'), B.asarray(y, dtype = 'float64'))
    attention = [layer for layer in model.layers if hasattr(layer, 'attention_weights')][0]
    return {p.name: B.to_numpy(p.grad) for p in model.parameters()}, attention.attention_weights


@pytest.mark.parametrize('causal', [False, True])
@pytest.mark.parametrize('make_layer', [lambda c: Attention(causal = c), lambda c: MultiHeadAttention(2, causal = c)])
def test_torch_manual_and_auto_agree_with_numpy_manual(make_layer, causal):
    reference, _ = run('numpy', 'manual', make_layer, causal)
    for mode in ('manual', 'auto'):
        grads, weights = run('torch', mode, make_layer, causal)
        assert isinstance(weights, torch.Tensor) and not weights.requires_grad
        assert set(grads) == set(reference)
        for name in reference:
            assert np.allclose(grads[name], reference[name], atol = 1e-8), (mode, name)
