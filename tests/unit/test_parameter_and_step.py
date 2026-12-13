# -*- coding: utf-8 -*-

"""
Parameter, the layer contract in the base class, Optimizer.step bookkeeping and the
Sequential training step.
"""

import numpy as np
from ztlearn import backend as B
import pytest

from ztlearn.parameter import Parameter
from ztlearn.optimizers import OptimizationFunction, register_opt, SGD, Adam
from ztlearn.dl.layers import Dense, Activation, Flatten
from ztlearn.dl.models import Sequential


def sgd(lr = 0.1):
    return register_opt(optimizer_name = 'sgd', lr = lr, decay_lr = False)


def test_parameter_defaults():
    value     = np.ones((2, 3))
    parameter = Parameter(value, 'dense_2/weights')

    assert parameter.value is value and parameter.grad is None
    assert parameter.name == 'dense_2/weights' and parameter.trainable is True


def test_dense_build_names_shapes_and_attributes():
    layer = Dense(3, input_shape = (4,))
    layer.build()

    weights, bias = layer.parameters()
    assert (weights.name, bias.name) == ('dense/weights', 'dense/bias')
    assert weights.value.shape == (4, 3) and bias.value.shape == (1, 3)
    assert layer.weights is weights and layer.bias is bias
    assert layer.parameters()[0] is weights


def test_name_is_read_at_build_time_and_build_needs_a_shape():
    layer      = Dense(3)
    layer.name = 'head'
    with pytest.raises(ValueError):
        layer.build()

    layer.build((4,))
    assert [p.name for p in layer.parameters()] == ['head/weights', 'head/bias']


def test_trainable_reaches_the_parameters_and_the_input_gradient_is_unchanged():
    rng   = np.random.RandomState(0)
    layer = Dense(3, input_shape = (4,))
    layer.weight_initializer = 'he_uniform'
    layer.build()
    x, g  = B.asarray(rng.randn(2, 4)), B.asarray(rng.randn(2, 3))

    layer.forward(x, True)
    trained = layer.backward(g)

    layer.trainable = False
    assert all(p.trainable is False for p in layer.parameters())
    layer.forward(x, True)
    np.testing.assert_array_equal(B.to_numpy(layer.backward(g)), B.to_numpy(trained))


def test_step_updates_only_trainable_parameters_with_a_gradient():
    frozen, live, empty = Parameter(np.array([1.]), 'a', trainable = False), Parameter(np.array([1.]), 'b'), Parameter(np.array([1.]), 'c')
    frozen.grad, live.grad = np.array([1.]), np.array([1.])
    optimizer = OptimizationFunction.resolve(sgd(0.5))

    optimizer.step([frozen, live, empty])

    assert frozen.value[0] == 1. and empty.value[0] == 1. and live.value[0] == 0.5
    assert live.grad is not None and frozen.grad is not None


def test_step_count_starts_at_one_when_a_parameter_is_unfrozen_later():
    optimizer = OptimizationFunction.resolve(register_opt(optimizer_name = 'adam', lr = 0.1, decay_lr = False))
    p, q      = Parameter(np.array([1.]), 'p'), Parameter(np.array([1.]), 'q', trainable = False)
    for _ in range(3):
        p.grad, q.grad = np.array([0.5]), np.array([0.5])
        optimizer.step([p, q])

    q.trainable = True
    optimizer.step([p, q])

    # first update of q from fresh state moves it by lr (bias corrected m / sqrt(v) is 1)
    assert q.value[0] == pytest.approx(0.9, abs = 1e-6)
    assert optimizer.parameter_states['q']['t'] == 1 and optimizer.parameter_states['p']['t'] == 4


def test_step_rejects_duplicate_names_and_wrong_gradient_shape_without_updating():
    optimizer = OptimizationFunction.resolve(sgd())
    a, b      = Parameter(np.array([1.]), 'same'), Parameter(np.array([2.]), 'same')
    a.grad, b.grad = np.array([1.]), np.array([1.])
    with pytest.raises(ValueError):
        optimizer.step([a, b])

    c, d = Parameter(np.array([1.]), 'c'), Parameter(np.array([1., 1.]), 'd')
    c.grad, d.grad = np.array([1.]), np.array([1.])
    with pytest.raises(ValueError):
        optimizer.step([c, d])

    assert (a.value[0], b.value[0], c.value[0]) == (1., 2., 1.)


def test_resolve():
    adam = Adam(lr = 0.01)

    assert OptimizationFunction.resolve(adam) is adam
    assert type(OptimizationFunction.resolve('adam')) is Adam
    assert OptimizationFunction.resolve('adam') is not OptimizationFunction.resolve('adam')
    assert OptimizationFunction.resolve(register_opt(optimizer_name = 'adam', lr = 0.5)).lr == 0.5
    assert type(OptimizationFunction.resolve({})) is SGD and type(OptimizationFunction.resolve(None)) is SGD
    with pytest.raises(Exception):
        OptimizationFunction.resolve('no_such_optimizer')
    assert type(Adam().get_learning_rate(3)) is float


def build_model(prefix = ''):
    B.seed(0)
    model = Sequential(init_method = 'he_uniform', layer_prefix = prefix)
    model.add(Dense(4, activation = 'relu', input_shape = (3,)))
    model.add(Dense(2))
    return model


def test_sequential_names_and_parameters_in_layer_order():
    model = build_model('m_')

    assert [layer.name for layer in model.layers] == ['m_dense_1', 'm_activation_1', 'm_dense_2']
    assert [p.name for p in model.parameters()] == ['m_dense_1/weights', 'm_dense_1/bias', 'm_dense_2/weights', 'm_dense_2/bias']


def test_train_on_batch_one_sgd_step_and_gradients_cleared():
    model = build_model()
    model.compile(loss = 'mse', optimizer = sgd(0.1))
    rng   = np.random.RandomState(1)
    x, t  = B.asarray(rng.randn(5, 3)), B.asarray(rng.randn(5, 2))

    before   = [B.copy(p.value) for p in model.parameters()]
    output   = model.forward(x, True)
    model.backward(model.objective.backward(output, t))
    expected = [b - 0.1 * p.grad for b, p in zip(before, model.parameters())]
    for p in model.parameters():
        p.grad = None

    model.train_on_batch(x, t)

    for p, e in zip(model.parameters(), expected):
        np.testing.assert_allclose(B.to_numpy(p.value), B.to_numpy(e), rtol = 1e-12, atol = 1e-12)
        assert p.grad is None


def test_compile_rules():
    model = build_model()
    with pytest.raises(RuntimeError):
        model.train_on_batch(np.zeros((1, 3)), np.zeros((1, 2)))

    adam = Adam()
    model.compile(loss = 'mse', optimizer = adam)
    model.compile(loss = 'mse', optimizer = adam)      # same model, same instance: allowed
    with pytest.raises(ValueError):
        build_model().compile(loss = 'mse', optimizer = adam)

    stacked = Sequential()
    stacked.layers.extend(build_model().layers)
    stacked.layers.extend(build_model().layers)
    with pytest.raises(ValueError) as error:
        stacked.compile(loss = 'mse', optimizer = 'sgd')
    assert 'dense_1/weights' in str(error.value)


def test_model_without_parameters_trains():
    model = Sequential()
    model.add(Flatten(input_shape = (2, 2)))
    model.compile(loss = 'mse', optimizer = 'sgd')

    model.train_on_batch(np.ones((3, 2, 2)), np.ones((3, 4)))
