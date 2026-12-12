# -*- coding: utf-8 -*-
"""REFAC-003 AC-20 (layers call the primitives) and AC-21 (Python float hyperparameters)."""

import functools

import numpy as np
import pytest

PRIMITIVES = ['conv2d_forward', 'conv2d_backward', 'max_pool2d_forward', 'max_pool2d_backward',
              'avg_pool2d_forward', 'avg_pool2d_backward', 'embedding_lookup', 'embedding_backward']


@pytest.fixture
def recorder(B):
    """ replaces each primitive by a wrapper that counts its calls """
    calls, originals = {name: 0 for name in PRIMITIVES}, {}
    for name in PRIMITIVES:
        original = getattr(B, name)
        originals[name] = vars(B).get(name, None)

        def make(name = name, original = original):
            @functools.wraps(original)
            def wrapper(*args, **kwargs):
                calls[name] += 1
                return original(*args, **kwargs)
            return wrapper
        setattr(B, name, make())
    yield calls
    for name, old in originals.items():
        if old is None:
            delattr(B, name)
        else:
            setattr(B, name, old)


def built(layer, shape):
    if hasattr(layer, 'weight_initializer'):
        layer.weight_initializer = 'he_uniform'
    layer.build(shape)
    return layer


def run_forward_backward(layer, x):
    out = layer.forward(x, True)
    layer.backward(np.ones(out.shape))


def test_ac20_conv2d_calls_its_primitives_once_each(recorder):
    """AC-20: one forward and backward of Conv2D calls conv2d_forward and conv2d_backward once each."""
    from ztlearn.dl.layers import Conv2D
    layer = built(Conv2D(filters = 3, kernel_size = (3, 3), padding = 'same'), (2, 6, 6))
    run_forward_backward(layer, np.random.RandomState(0).randn(2, 2, 6, 6))
    assert {k: v for k, v in recorder.items() if v} == {'conv2d_forward': 1, 'conv2d_backward': 1}


def test_ac20_max_pooling_calls_its_primitives_once_each(recorder):
    """AC-20: MaxPooling2D calls max_pool2d_forward and max_pool2d_backward once each."""
    from ztlearn.dl.layers import MaxPooling2D
    layer = built(MaxPooling2D(pool_size = (2, 2), strides = (2, 2)), (2, 6, 6))
    run_forward_backward(layer, np.random.RandomState(0).randn(2, 2, 6, 6))
    assert {k: v for k, v in recorder.items() if v} == {'max_pool2d_forward': 1, 'max_pool2d_backward': 1}


def test_ac20_average_pooling_calls_its_primitives_once_each(recorder):
    """AC-20: AveragePool2D calls avg_pool2d_forward and avg_pool2d_backward once each."""
    from ztlearn.dl.layers import AveragePool2D
    layer = built(AveragePool2D(pool_size = (2, 2), strides = (2, 2)), (2, 6, 6))
    run_forward_backward(layer, np.random.RandomState(0).randn(2, 2, 6, 6))
    assert {k: v for k, v in recorder.items() if v} == {'avg_pool2d_forward': 1, 'avg_pool2d_backward': 1}


def test_ac20_embedding_calls_its_primitives_once_each(recorder):
    """AC-20: Embedding calls embedding_lookup and embedding_backward once each."""
    from ztlearn.dl.layers import Embedding
    layer = built(Embedding(5, 3, input_length = 4), (4,))
    run_forward_backward(layer, np.random.RandomState(0).randint(0, 5, (2, 4)))
    assert {k: v for k, v in recorder.items() if v} == {'embedding_lookup': 1, 'embedding_backward': 1}


def test_ac20_layer_results_come_from_the_primitive(B):
    """AC-20: a primitive replaced by a sentinel changes the layer output, so the layer holds no maths of its own."""
    from ztlearn.dl.layers import MaxPooling2D
    layer = built(MaxPooling2D(pool_size = (2, 2), strides = (2, 2)), (1, 4, 4))
    original = B.max_pool2d_forward
    B.max_pool2d_forward = lambda x, pool_size, strides, padding: (np.full((1, 1, 2, 2), 42.0), None)
    try:
        out = layer.forward(np.random.RandomState(0).randn(1, 1, 4, 4), False)
    finally:
        B.max_pool2d_forward = original
    assert np.all(out == 42.0)


# ------------------------------------------------------------------ AC-21

OPTIMIZERS = ['sgd', 'sgd_momentum', 'nestrov', 'adam', 'adamax', 'adagrad', 'rmsprop', 'adadelta']


@pytest.mark.parametrize('name', OPTIMIZERS)
@pytest.mark.parametrize('decay', [True, False], ids = ['decay', 'no-decay'])
@pytest.mark.parametrize('step_size', [None, 5], ids = ['no-step-size', 'step-size'])
def test_ac21_get_learning_rate_returns_python_float(name, decay, step_size):
    """AC-21: get_learning_rate returns float (not a numpy scalar) with and without decay."""
    from ztlearn.optimizers import OptimizationFunction, register_opt
    kwargs = dict(optimizer_name = name, lr = 0.01, decay_lr = decay)
    if step_size is not None:
        kwargs['step_size'] = step_size
    optimizer = OptimizationFunction.resolve(register_opt(**kwargs))
    for epoch in (0, 1, 2, 7, 100):
        lr = optimizer.get_learning_rate(epoch)
        assert type(lr) is float, (epoch, type(lr))
        assert 0 < lr <= 0.01 + 1e-15


@pytest.mark.parametrize('decay_name', ['step', 'step_decay', 'exponential', 'exponential_decay', 'inverse',
                                        'inverse_time_decay', 'nat_exponential', 'natural_exponential_decay'])
def test_ac21_every_decay_function_returns_python_float(decay_name):
    """AC-21: every DecayFunction result is a Python float."""
    from ztlearn.decayers import DecayFunction
    for epoch in (1, 3, 25):
        value = DecayFunction(lr = 0.1, name = decay_name, decay = 1e-3, epoch = epoch, min_lr = 0.0, max_lr = np.inf,
                              step_size = 10).decompose
        assert type(value) is float, (decay_name, epoch, type(value))
        assert np.isfinite(value) and value > 0


@pytest.mark.parametrize('optimizer_name', ['sgd', 'adam'])
def test_ac21_float32_dense_model_stays_float32(optimizer_name):
    """AC-21: training a Dense model whose parameters were cast to float32 leaves them float32."""
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense
    from ztlearn.optimizers import register_opt

    from ztlearn import backend as B
    B.set_floatx('float32')  # S11: the autouse fixture's float64 is restored after the test
    B.seed(0)
    model = Sequential(init_method = 'he_uniform')
    model.add(Dense(5, activation = 'relu', input_shape = (4,)))
    model.add(Dense(3))
    model.compile(loss = 'mean_squared_error', optimizer = register_opt(optimizer_name = optimizer_name, lr = 0.01))

    for p in model.parameters():
        p.value = p.value.astype(np.float32)
    before = [p.value.copy() for p in model.parameters()]

    rng = np.random.RandomState(1)
    x   = rng.randn(6, 4).astype(np.float32)
    y   = rng.randn(6, 3).astype(np.float32)
    for epoch in range(3):
        model.train_on_batch(x, y, epoch_num = epoch)

    for p, old in zip(model.parameters(), before):
        assert p.value.dtype == np.float32, (p.name, p.value.dtype)
        assert p.value.shape == old.shape
    assert any(not np.array_equal(p.value, old) for p, old in zip(model.parameters(), before)), 'nothing was trained'
