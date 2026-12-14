# -*- coding: utf-8 -*-
"""Unit tests of SparseCategoricalCrossEntropy and of Trainer's label conversion. Inputs go through the backend and
results are read with B.to_numpy, so the tests do not depend on the active backend. Expected values are hand-calculated."""

import math

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.dl.layers import Dense
from ztlearn.dl.models import Sequential
from ztlearn.objectives import ObjectiveFunction


def val(x):
    return np.asarray(B.to_numpy(x))


def scce():
    return ObjectiveFunction('scce')


def test_registry_names_and_label_dtype():
    assert ObjectiveFunction('scce').name == 'SparseCategoricalCrossEntropy'
    assert ObjectiveFunction('sparse_categorical_crossentropy').name == 'SparseCategoricalCrossEntropy'
    assert ObjectiveFunction('scce').label_dtype == 'int64'
    assert ObjectiveFunction('cce').label_dtype is None
    assert ObjectiveFunction('mse').label_dtype is None


def test_loss_known_values():
    assert float(val(scce().forward(B.asarray([[0., 0.]]), [0]))) == pytest.approx(math.log(2), abs = 1e-12)
    assert float(val(scce().forward(B.asarray([[1., 2., 3.]]), [2]))) == pytest.approx(0.40760596444438, abs = 1e-12)
    assert float(val(scce().forward(B.asarray([[[0., 0.], [0., 0.]]]), [[0, 1]]))) == pytest.approx(2 * math.log(2), abs = 1e-12)


def test_derivative_known_values():
    grad = val(scce().backward(B.asarray([[1., 2., 3.]]), [2]))
    assert np.allclose(grad, [[0.09003057, 0.24472847, -0.33475904]], atol = 1e-8)


def test_large_logits_are_finite():
    assert float(val(scce().forward(B.asarray([[1000., 0.]]), [1]))) == pytest.approx(1000.0, abs = 1e-9)
    assert np.all(np.isfinite(val(scce().backward(B.asarray([[1000., -1000.]]), [1]))))


def test_accuracy_known_value_and_first_maximum_on_ties():
    assert float(val(scce().accuracy(B.asarray([[1., 3.], [2., 0.]]), [1, 1]))) == pytest.approx(0.5)
    assert float(val(scce().accuracy(B.asarray([[1., 1.]]), [0]))) == pytest.approx(1.0)


@pytest.mark.parametrize('labels', [[1, 0], np.array([1, 0], dtype = np.int32), np.array([1., 0.]), np.array([1, 0], dtype = np.uint8)])
def test_label_forms_give_the_same_loss(labels):
    z = B.asarray([[0.5, 1.5, -1.], [2., 0., 1.]])
    assert float(val(scce().forward(z, labels))) == pytest.approx(float(val(scce().forward(z, [1, 0]))), abs = 1e-12)


def test_loss_keeps_the_dtype_of_the_logits():
    z = B.asarray([[1., 2., 3.]], dtype = 'float32')
    assert B.dtype(scce().forward(z, [2]))  == 'float32'
    assert B.dtype(scce().backward(z, [2])) == 'float32'


def test_single_class_gives_zero():
    z = B.asarray([[3.], [-2.]])
    assert float(val(scce().forward(z, [0, 0]))) == 0.0
    assert np.all(val(scce().backward(z, [0, 0])) == 0.0)


@pytest.mark.parametrize('method', ['forward', 'backward', 'accuracy'])
@pytest.mark.parametrize('labels', [[-1, 0], [3, 0], [100, 0]])
def test_label_out_of_range_raises_index_error(method, labels):
    z = B.asarray([[0., 1., 2.], [2., 1., 0.]])
    with pytest.raises(IndexError):
        getattr(scce(), method)(z, labels)


@pytest.mark.parametrize('method', ['forward', 'backward', 'accuracy'])
def test_wrong_shapes_raise_value_error(method):
    z = B.asarray([[0., 1., 2.], [2., 1., 0.]])
    for labels in ([[0], [1]], [[1, 0, 0], [0, 1, 0]], 1):
        with pytest.raises(ValueError):
            getattr(scce(), method)(z, labels)
    with pytest.raises(ValueError):
        getattr(scce(), method)(B.asarray([0., 1.]), [0])
    with pytest.raises(ValueError):
        getattr(scce(), method)(B.zeros((1, 1, 2, 2)), [[[0, 0], [0, 0]]])


def test_trainer_passes_labels_in_the_dtype_of_the_objective(monkeypatch):
    seen = []
    model = Sequential(init_method = 'he_uniform')
    model.add(Dense(3, input_shape = (2,)))
    model.compile(loss = 'scce', optimizer = 'sgd')

    original = model.objective.forward
    def spy(predictions, targets, *args):
        seen.append(B.dtype(targets))
        return original(predictions, targets, *args)
    monkeypatch.setattr(model.objective, 'forward', spy)

    x = np.ones((4, 2))
    model.test_on_batch(x, [0, 1, 2, 0])
    model.test_on_batch(x, np.array([0., 1., 2., 0.]))
    assert seen == ['int64', 'int64']

    model.compile(loss = 'cce', optimizer = 'sgd')
    seen[:] = []
    original = model.objective.forward
    monkeypatch.setattr(model.objective, 'forward', spy)
    model.test_on_batch(x, np.eye(3)[[0, 1, 2, 0]])
    assert seen == [B.floatx()]
