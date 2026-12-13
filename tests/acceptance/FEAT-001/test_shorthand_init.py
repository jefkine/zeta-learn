# -*- coding: utf-8 -*-
"""FEAT-001 AC-06 (activation shorthand inside a container) and AC-07 (the model's initialiser reaches nested layers)."""

import numpy as np
import pytest

import f1common as common


# ------------------------------------------------------------------ AC-06

@pytest.mark.parametrize('kind', ['stack', 'residual'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_shorthand_equals_explicit_activation_child(backend_name, kind):
    """AC-06: in a container Dense(8, activation = 'relu') is followed by a child Activation with that function; forward and backward equal those of the same container with an explicit Activation('relu') child, bit-for-bit."""
    from ztlearn.dl.layers import Stack, Residual, Dense, Activation
    common.need(backend_name)
    common.setup(backend_name)
    cls = Stack if kind == 'stack' else Residual
    short    = cls(Dense(8, activation = 'relu'), Dense(8, activation = 'tanh'), Dense(8))
    explicit = cls(Dense(8), Activation('relu'), Dense(8), Activation('tanh'), Dense(8))
    for layer in (short, explicit):
        layer.build((8,))
        common.seed_params(layer.parameters(), 51)
    assert [type(c).__name__ for c in short.sublayers()] == ['Dense', 'Activation', 'Dense', 'Activation', 'Dense']
    assert [c.activation_name for c in short.sublayers() if type(c).__name__ == 'Activation'] == ['relu', 'tanh']
    assert [c.name.split('/')[-1] for c in short.sublayers()] == [c.name.split('/')[-1] for c in explicit.sublayers()]
    assert [p.name.split('/', 1)[1] for p in short.parameters()] == [p.name.split('/', 1)[1] for p in explicit.parameters()]
    x = common.as_input(np.random.RandomState(52).randn(4, 8))
    g = common.as_input(np.random.RandomState(53).randn(4, 8))
    common.assert_equal(short.forward(x, True), explicit.forward(x, True), 'forward')
    common.assert_equal(short.backward(g), explicit.backward(g), 'input gradient')
    for a, b in zip(short.parameters(), explicit.parameters()):
        common.assert_equal(a.grad, b.grad, a.name)


def test_ac06_shorthand_in_a_model_is_counted_like_any_other_child():
    """AC-06 (4.2): the inserted Activation is a child counted per class: an explicit Activation after it is activation_2."""
    from ztlearn.dl.layers import Residual, Dense, Activation
    common.setup()
    res = Residual(Dense(6, activation = 'relu'), Activation('tanh'), Dense(6))
    res.name = 'r'
    res.build((6,))
    assert [c.name for c in res.sublayers()] == ['r/dense_1', 'r/activation_1', 'r/activation_2', 'r/dense_2']


# ------------------------------------------------------------------ AC-07

def initializer_model(method):
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Conv2D, Residual, Stack, BatchNormalization, Activation
    model = Sequential(init_method = method)
    model.add(Conv2D(2, kernel_size = (3, 3), input_shape = (2, 6, 6), padding = 'same'))
    model.add(Residual(Stack(Conv2D(2, kernel_size = (3, 3), padding = 'same'), BatchNormalization(), Activation('relu')),
                       Residual(Conv2D(2, kernel_size = (3, 3), padding = 'same'))))
    return model


@pytest.mark.parametrize('method', ['he_uniform', 'glorot_normal'])
def test_ac07_every_nested_layer_with_an_initializer_reports_the_models_method(method):
    """AC-07: in Sequential(init_method = m), every nested layer that has weight_initializer reports m (two different registered methods)."""
    common.setup()
    model = initializer_model(method)
    layers = model.all_layers()
    with_init = [l for l in layers if hasattr(l, 'weight_initializer')]
    assert [l.name for l in with_init] == ['conv2d_1', 'residual_1/stack_1/conv2d_1', 'residual_1/residual_1/conv2d_1']
    assert all(l.weight_initializer == method for l in with_init)


@pytest.mark.parametrize('method', ['he_uniform', 'glorot_normal'])
def test_ac07_dense_layers_nested_in_composites_report_the_method_too(method):
    """AC-07: nested Dense layers (and an Activation-shorthand Dense in a Stack) report the model's method."""
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense, Residual, Stack
    common.setup()
    model = Sequential(init_method = method)
    model.add(Dense(4, input_shape = (4,)))
    model.add(Residual(Stack(Dense(4, activation = 'relu'), Dense(4))))
    dense = [l for l in model.all_layers() if type(l).__name__ == 'Dense']
    assert len(dense) == 3 and all(l.weight_initializer == method for l in dense)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('method', ['he_uniform', 'glorot_normal'])
def test_ac07_nested_dense_draws_like_a_top_level_dense_at_the_same_point_of_the_stream(backend_name, method):
    """AC-07: with the backend seeded the same, a nested Dense gets the same weights as a top-level Dense of the same shape drawn at the same point of the random stream."""
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense, Residual, Stack
    common.need(backend_name)
    common.setup(backend_name, seed = 123)
    nested = Sequential(init_method = method)
    nested.add(Dense(8, input_shape = (6,)))
    nested.add(Residual(Stack(Dense(8, activation = 'relu'), Dense(8))))
    nested.add(Dense(3))
    nested_w = [common.to_np(p.value) for p in nested.parameters() if p.name.endswith('/weights')]

    common.setup(backend_name, seed = 123)
    flat = Sequential(init_method = method)
    flat.add(Dense(8, input_shape = (6,)))
    flat.add(Dense(8, activation = 'relu'))
    flat.add(Dense(8))
    flat.add(Dense(3))
    flat_w = [common.to_np(p.value) for p in flat.parameters() if p.name.endswith('/weights')]

    assert len(nested_w) == len(flat_w) == 4
    for a, b in zip(nested_w, flat_w):
        assert a.shape == b.shape and np.array_equal(a, b)
    assert not np.array_equal(nested_w[1], nested_w[2])
