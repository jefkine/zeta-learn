import numpy as np
import pytest

from gradcheck import tensor, to_np

from ztlearn import backend as B
from ztlearn import activations
from ztlearn.activations import ActivationFunction
from ztlearn.initializers import InitializeWeights
from ztlearn.dl.models import Sequential
from ztlearn.dl.layers import RNN, GRU, LSTM, Dense, Conv2D


@pytest.mark.parametrize('name', sorted(InitializeWeights._methods))
@pytest.mark.parametrize('floatx', ['float32', 'float64'])
def test_every_initializer_returns_floatx(name, floatx):
    B.set_floatx(floatx)
    assert B.dtype(InitializeWeights(name).initialize_weights((3, 3))) == floatx


def test_softplus_derivative_is_sigmoid_without_building_a_sigmoid(monkeypatch):
    x     = np.array([-3., -0.5, 0., 2., 40.])
    built = []
    original = activations.Sigmoid.__init__
    monkeypatch.setattr(activations.Sigmoid, '__init__', lambda self, *a: built.append(1) or original(self, *a))
    got = to_np(ActivationFunction('softplus').backward(tensor(x), tensor(np.ones_like(x))))
    assert built == []
    assert np.allclose(got, 1. / (1. + np.exp(-x)))


@pytest.mark.parametrize('layer_type', [RNN, GRU, LSTM])
def test_recurrent_layers_build_activations_once_and_follow_name_changes(layer_type, monkeypatch):
    count = []
    original = ActivationFunction.__init__
    monkeypatch.setattr(ActivationFunction, '__init__', lambda self, *a, **k: count.append(1) or original(self, *a, **k))

    model = Sequential(init_method = 'glorot_uniform')
    model.add(layer_type(4, input_shape = (3, 5)))
    model.compile(loss = 'mean_squared_error', optimizer = 'sgd')
    x = np.random.RandomState(0).rand(2, 3, 5)
    model.train_on_batch(x, x)
    built = len(count)
    for _ in range(3):
        model.train_on_batch(x, x)
        model.predict(x)
    assert len(count) == built

    layer = model.layers[0]
    layer.activation = 'relu'
    layer.forward(B.asarray(x, dtype = B.floatx()))
    assert len(count) > built # a changed name builds a new object
    assert layer.activation_objects()[1].name == 'ReLU' if layer_type is not RNN else layer.activation_object().name == 'ReLU'


def test_conv_loop_bias_gradient_owns_its_data():
    from ztlearn.dl.layers import ConvLoop2D
    model = Sequential(init_method = 'he_uniform')
    model.add(ConvLoop2D(2, kernel_size = (2, 2), input_shape = (1, 4, 4)))
    x = B.asarray(np.random.RandomState(1).rand(2, 1, 4, 4), dtype = B.floatx())
    out = model.forward(x, True)
    model.backward(B.ones_like(out))
    grad = model.layers[0].bias.grad
    base = to_np(grad).base        # numpy: None when the array owns its data, an ndarray when it is a view; torch: the tensor behind the numpy view
    assert base is None or (not isinstance(base, np.ndarray) and B.size(base) == B.size(grad))


def test_regression_and_perceptron_convert_to_floatx():
    from ztlearn.ml.regression import LinearRegression, LogisticRegression
    from ztlearn.ml.classification import Perceptron
    B.set_floatx('float32')
    rng = np.random.RandomState(0)
    x   = rng.randn(20, 2)
    y   = (x[:, 0] > 0).astype(np.int64)
    lin = LinearRegression(epochs = 3); lin.fit(x, x[:, 0]); assert B.dtype(lin.predict(x)) == 'float32'
    log = LogisticRegression(epochs = 3); log.fit(x, y); assert B.dtype(log.predict(x)) == 'float32'
    per = Perceptron(epochs = 3); per.fit(x, np.eye(2)[y]); assert B.dtype(per.predict(x)) == 'float32'
    assert x.dtype == np.float64
