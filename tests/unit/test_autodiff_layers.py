# -*- coding: utf-8 -*-
"""Unit tests of REFAC-006 slice 2: detach, base Layer.backward, traced layer state."""

import gc

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn import autodiff
from ztlearn.dl.layers import Layer, Dense, BatchNormalization
from ztlearn.dl.models import Sequential


@pytest.fixture
def auto():
    previous = B.get_differentiation()
    B.set_differentiation('auto')
    yield
    B.set_differentiation(previous)


@pytest.mark.usefixtures('numpy_only')
def test_detach_is_the_same_array_for_plain_input():
    x = np.arange(6.).reshape(2, 3)
    assert B.detach(x) is x


@pytest.mark.usefixtures('numpy_only')
def test_detach_gives_the_plain_value_of_a_variable(auto):
    x = np.arange(6.).reshape(2, 3)
    d = B.detach(autodiff.Variable(x))
    assert type(d) is np.ndarray
    np.testing.assert_array_equal(d, x)


def test_base_layer_backward_names_class_and_mentions_auto():
    class Mine(Layer):
        def forward(self, inputs, training = False):
            return inputs

    with pytest.raises(NotImplementedError) as info:
        Mine().backward(np.zeros((1, 1)))
    assert 'Mine' in str(info.value) and 'auto' in str(info.value)


@pytest.mark.usefixtures('numpy_only')
def test_batch_normalization_buffers_stay_plain_in_auto_mode(auto):
    layer = BatchNormalization()
    layer.build((3,))
    x = np.random.RandomState(0).randn(5, 3).astype('float32')
    with autodiff.record(layer.parameters()):
        out = layer.forward(autodiff.Variable(x), True)
    assert type(layer.running_mean) is np.ndarray and type(layer.running_var) is np.ndarray
    del out
    gc.collect()


@pytest.mark.usefixtures('numpy_only')
def test_dense_does_not_keep_a_variable_after_the_batch(auto):
    model = Sequential()
    model.add(Dense(2, input_shape = (3,)))
    model.compile('mean_squared_error', 'sgd')
    model.train_on_batch(np.ones((4, 3)), np.ones((4, 2)))
    gc.collect()
    assert not [o for o in gc.get_objects() if isinstance(o, autodiff.Variable)]


@pytest.mark.parametrize('shape', [(5, 3), (4, 3, 2, 2)])
@pytest.mark.usefixtures('numpy_only')
def test_batch_norm_layer_tape_gradients_match_its_hand_written_backward(shape):
    rng   = np.random.RandomState(1)
    x     = rng.randn(*shape)
    gamma = rng.rand(3) + 0.5
    beta  = rng.randn(3)
    r     = rng.randn(*shape)

    previous = B.get_differentiation()
    try:
        B.set_differentiation('manual')
        hand = BatchNormalization(eps = 0.01)
        hand.build((3,))
        hand.gamma.value, hand.beta.value = gamma.copy(), beta.copy()
        hand.forward(x, True)
        dx = hand.backward(r)

        B.set_differentiation('auto')
        layer = BatchNormalization(eps = 0.01)
        layer.build((3,))

        def f(x, gamma, beta):
            layer.gamma.value, layer.beta.value = gamma, beta
            return B.sum(layer.forward(x, True) * r)

        grads = autodiff.gradient(f)(x, gamma, beta)
    finally:
        B.set_differentiation(previous)

    for tape_grad, expected in zip(grads, (dx, hand.gamma.grad, hand.beta.grad)):
        np.testing.assert_allclose(tape_grad, expected, rtol = 1e-9, atol = 1e-12)
