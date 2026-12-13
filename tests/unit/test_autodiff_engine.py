# -*- coding: utf-8 -*-
"""Unit tests of the autodiff engine: index_add, tape mechanics and rules that the acceptance tests do not reach."""

import gc

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn import autodiff
from ztlearn.parameter import Parameter


@pytest.fixture
def auto():
    before = B.get_differentiation()
    B.set_differentiation('auto')
    yield autodiff
    B.set_differentiation(before)


def live_variables():
    gc.collect()
    return sum(1 for o in gc.get_objects() if isinstance(o, autodiff.Variable))


# index_add -------------------------------------------------------------------

def test_index_add_accumulates_repeated_indices_and_leaves_input_alone():
    x = B.asarray(np.zeros((4, 2)))
    y = B.index_add(x, B.asarray(np.array([1, 1, 3])), B.asarray(np.array([[1., 2.], [10., 20.], [5., 5.]])))
    assert np.array_equal(B.to_numpy(y), np.array([[0, 0], [11, 22], [0, 0], [5, 5]], dtype = float))
    assert np.array_equal(B.to_numpy(x), np.zeros((4, 2)))


@pytest.mark.usefixtures('numpy_only')
def test_index_add_is_in_the_backend_namespace():
    from ztlearn.backend import numpy_backend
    assert 'index_add' in numpy_backend.__all__


# mode selection --------------------------------------------------------------

@pytest.mark.usefixtures('numpy_only')
def test_manual_mode_functions_are_unwrapped():
    from ztlearn.backend import numpy_backend
    before = B.get_differentiation()
    B.set_differentiation('manual')
    try:
        assert B.get_differentiation() == 'manual'
        assert B.tanh is numpy_backend.tanh
    finally:
        B.set_differentiation(before)


@pytest.mark.usefixtures('numpy_only')
def test_auto_mode_functions_pass_plain_arguments_through():
    from ztlearn.backend import numpy_backend
    before = B.get_differentiation()
    B.set_differentiation('auto')
    try:
        assert B.tanh is not numpy_backend.tanh
        assert np.array_equal(B.tanh(np.ones(2)), np.tanh(np.ones(2)))
    finally:
        B.set_differentiation(before)


# tape mechanics --------------------------------------------------------------

@pytest.mark.usefixtures('numpy_only')
def test_gradient_of_a_hand_computed_function(auto):
    a = np.array([1.0, 2.0, 3.0])
    g = auto.gradient(lambda x: B.sum(x * x * 3.0))(a)
    assert np.array_equal(g, np.array([6.0, 12.0, 18.0]))


@pytest.mark.usefixtures('numpy_only')
def test_nothing_survives_a_backward(auto):
    base = live_variables()
    x    = autodiff.Variable(np.ones(3))
    with autodiff.record():
        y = B.sum(B.tanh(x) * 2.0)
    autodiff.backward(y, [x])
    del y
    assert live_variables() == base + 1  # only x


@pytest.mark.usefixtures('numpy_only')
def test_nothing_survives_a_raising_block(auto):
    base = live_variables()
    p    = Parameter(np.ones(3), 'p')
    try:
        with autodiff.record([p]):
            B.sum(p.value * 2.0)
            raise KeyError('x')
    except KeyError:
        pass
    assert live_variables() == base
    assert isinstance(p.value, np.ndarray)


@pytest.mark.usefixtures('numpy_only')
def test_parameter_listed_twice_is_restored_to_the_plain_array(auto):
    p      = Parameter(np.ones(3), 'p')
    before = p.value
    with autodiff.record([p, p]):
        y = B.sum(p.value)
    assert p.value is before
    autodiff.backward(y, [p])
    assert np.array_equal(p.grad, np.ones(3))


@pytest.mark.usefixtures('numpy_only')
def test_backward_inside_the_block_is_rejected(auto):
    x = autodiff.Variable(np.ones(3))
    with autodiff.record():
        y = B.sum(x)
        with pytest.raises(RuntimeError):
            autodiff.backward(y, [x])


@pytest.mark.usefixtures('numpy_only')
def test_gradients_do_not_alias_each_other(auto):
    x = autodiff.Variable(np.ones(3))
    z = autodiff.Variable(np.ones(3))
    with autodiff.record():
        y = B.sum(x + z)
    autodiff.backward(y, [x, z])
    x.grad[0] = 7.0
    assert z.grad[0] == 1.0


# rules -----------------------------------------------------------------------

@pytest.mark.usefixtures('numpy_only')
def test_float32_gradients_stay_float32_through_maximum_where_and_clip(auto):
    x = autodiff.Variable(np.array([[-1.0, 0.5], [2.0, -0.3]], dtype = 'float32'))
    with autodiff.record():
        y = B.sum(B.where(x > 0, B.maximum(x, 0.0), B.clip(x, -0.5, 0.5)))
    autodiff.backward(y, [x])
    assert x.grad.dtype == np.float32
    assert np.array_equal(x.grad, np.array([[0, 1], [1, 1]], dtype = 'float32'))


@pytest.mark.usefixtures('numpy_only')
def test_index_add_rule(auto):
    x = np.arange(6.).reshape(3, 2)
    v = np.array([[1., 2.], [3., 4.]])
    idx = np.array([0, 0])
    r = np.random.RandomState(0).uniform(-1, 1, (3, 2))
    gx, gv = autodiff.gradient(lambda a, b: B.sum(B.index_add(a, idx, b) * r))(x, v)
    assert np.array_equal(gx, r)
    assert np.array_equal(gv, np.stack([r[0], r[0]]))


@pytest.mark.usefixtures('numpy_only')
def test_variable_as_clip_bound_raises(auto):
    x = autodiff.Variable(np.ones(3))
    with pytest.raises(NotImplementedError):
        B.clip(x, autodiff.Variable(np.zeros(3)), None)


@pytest.mark.usefixtures('numpy_only')
def test_astype_to_integer_and_pad_reflect_raise(auto):
    x = autodiff.Variable(np.ones((3, 3)))
    with pytest.raises(NotImplementedError):
        B.astype(x, 'int32')
    with pytest.raises(NotImplementedError):
        B.pad(x, ((1, 1), (1, 1)), mode = 'reflect')


@pytest.mark.usefixtures('numpy_only')
def test_pad_forms_of_pad_width(auto):
    x = np.arange(6.).reshape(2, 3)
    for width, shape in ((1, (4, 5)), ((1, 2), (5, 6)), (((1, 2),), (5, 6)), (((0, 1), (2, 0)), (3, 5))):
        r = np.ones(shape)
        g = autodiff.gradient(lambda a: B.sum(B.pad(a, width) * r))(x)
        assert np.array_equal(g, np.ones((2, 3)))


@pytest.mark.usefixtures('numpy_only')
def test_max_splits_the_gradient_over_ties(auto):
    g = autodiff.gradient(lambda a: B.sum(B.max(a, axis = 1)))(np.array([[1., 1., 0.]]))
    assert np.array_equal(g, np.array([[0.5, 0.5, 0.0]]))


@pytest.mark.usefixtures('numpy_only')
def test_matmul_with_vectors_and_batches(auto):
    r = np.random.RandomState(1)
    for shapes in (((3,), (3,)), ((3,), (3, 2)), ((2, 3), (3,)), ((4, 2, 3), (3, 5)), ((2, 3), (4, 3, 5))):
        a, b = r.uniform(-1, 1, shapes[0]), r.uniform(-1, 1, shapes[1])
        w    = r.uniform(-1, 1, np.shape(a @ b))
        ga, gb = autodiff.gradient(lambda x, y: B.sum((x @ y) * w))(a, b)
        assert ga.shape == a.shape and gb.shape == b.shape
        # hand derivation through the einsum identity
        if a.ndim == 1 and b.ndim == 1:
            assert np.allclose(ga, w * b) and np.allclose(gb, w * a)
        elif b.ndim == 1:
            assert np.allclose(ga, np.outer(w, b)) and np.allclose(gb, w @ a)
