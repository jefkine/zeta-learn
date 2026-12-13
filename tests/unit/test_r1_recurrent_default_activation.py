import numpy as np
from ztlearn import backend as B
import pytest

from gradcheck import tensor, to_np

from ztlearn.dl.layers import RNN, GRU, LSTM, Activation
from ztlearn.dl.models import Sequential


@pytest.mark.parametrize('cls', [RNN, GRU, LSTM])
def test_no_activation_adds_no_activation_layer(cls):
    model = Sequential()
    model.add(cls(3, activation = None, input_shape = (3, 4)))

    assert len(model.layers) == 1
    assert model.layers[0].layer_activation is None

    model = Sequential()
    model.add(cls(3, activation = 'tanh', input_shape = (3, 4)))

    assert [type(l).__name__ for l in model.layers] == [cls.__name__, 'Activation']


@pytest.mark.parametrize('cls', [RNN, GRU, LSTM])
def test_none_matches_explicit_tanh_output(cls):
    x = np.random.RandomState(1).randn(2, 3, 4)
    outs = []
    for act in (None, 'tanh'):
        B.seed(5)
        layer = cls(3, activation = act, input_shape = (3, 4))
        layer.weight_initializer = 'he_uniform'
        layer.build(None)
        outs.append(to_np(layer.forward(tensor(x))))
    assert np.allclose(outs[0], outs[1])
