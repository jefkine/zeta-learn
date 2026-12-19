# -*- coding: utf-8 -*-

"""
Finite-difference test of the backward pass of every objective class.

Convention checked. forward returns the mean loss over the batch (a scalar) and backward is
the gradient of that scalar with respect to the predictions: no factor of the batch size and no
composition with a softmax. For CategoricalCrossEntropy that gradient is -t / (N * p); its
composition with a softmax gives (p - t) / N at the logits, which has its own test below.
"""

import numpy as np
import pytest

from gradcheck import numerical_gradient, assert_gradients_close, tensor, to_np

from ztlearn.activations import ActivationFunction
from ztlearn.objectives import ObjectiveFunction

SEED  = 7
BATCH = 4
CLASS = 3

# class name -> a registry key of that class
KEYS = {cls.__name__: key for key, cls in ObjectiveFunction._functions.items()}


def one_hot_targets(rng):
    targets = np.zeros((BATCH, CLASS))
    targets[np.arange(BATCH), rng.randint(0, CLASS, size = BATCH)] = 1.
    return targets


def normal_pair(rng):
    return rng.randn(BATCH, CLASS), rng.randn(BATCH, CLASS)


def probability_pair(rng):
    return rng.uniform(0.1, 0.9, (BATCH, CLASS)), rng.uniform(0.1, 0.9, (BATCH, CLASS))


def hinge_pair(rng):
    # no margin (prediction - correct prediction + 1) within 1e-3 of the kink at 0
    while True:
        predictions = 2. * rng.randn(BATCH, CLASS)
        targets     = one_hot_targets(rng)
        correct     = predictions[np.arange(BATCH), np.argmax(targets, axis = 1)]
        margins     = predictions - correct[:, np.newaxis] + 1.
        if np.min(np.abs(margins)) > 1e-3:
            return predictions, targets


def binary_pair(rng):
    return rng.uniform(0.1, 0.9, (BATCH, CLASS)), rng.randint(0, 2, (BATCH, CLASS)).astype(np.float64)


def huber_pair(rng):
    # errors on both sides of delta = 1, none within 1e-3 of it
    while True:
        predictions = rng.uniform(-2., 2., (BATCH, CLASS))
        targets     = rng.uniform(-2., 2., (BATCH, CLASS))
        if np.min(np.abs(np.abs(predictions - targets) - 1.)) > 1e-3:
            return predictions, targets


def category_pair(rng):
    return rng.uniform(0.1, 0.9, (BATCH, CLASS)), one_hot_targets(rng)


def sparse_pair(rng):
    return rng.randn(BATCH, CLASS), rng.randint(0, CLASS, size = BATCH)


def masked_sparse_pair(rng):
    labels = rng.randint(0, CLASS, size = BATCH)
    labels[1] = -1 # one ignored position
    return rng.randn(BATCH, CLASS), labels


# class name -> data generator
CASES = {
    'MeanSquaredError'        : normal_pair,
    'HellingerDistance'       : probability_pair,
    'HingeLoss'               : hinge_pair,
    'BinaryCrossEntropy'      : binary_pair,
    'CategoricalCrossEntropy' : category_pair,
    'KLDivergence'            : probability_pair,
    'HuberLoss'               : huber_pair,
    'SparseCategoricalCrossEntropy' : sparse_pair,
    'MaskedSparseCategoricalCrossEntropy' : masked_sparse_pair
}

PARAMS = [pytest.param(name, id = name) for name in sorted(KEYS)]


def test_every_objective_class_has_a_case():
    assert sorted(CASES) == sorted(KEYS)


@pytest.mark.parametrize('name', PARAMS)
def test_derivative(name):
    rng                     = np.random.RandomState(SEED)
    predictions, targets    = CASES[name](rng)
    objective               = ObjectiveFunction(KEYS[name])

    def mean_loss():
        return float(to_np(objective.forward(tensor(predictions), tensor(targets))))

    numeric  = numerical_gradient(mean_loss, predictions)
    analytic = objective.backward(tensor(predictions), tensor(targets))

    assert np.ndim(to_np(objective.forward(tensor(predictions), tensor(targets)))) == 0
    assert_gradients_close(analytic, numeric)


def test_categorical_crossentropy_through_softmax_gives_p_minus_t_over_n():
    rng                  = np.random.RandomState(SEED)
    logits               = rng.randn(BATCH, CLASS)
    targets              = one_hot_targets(rng)
    probabilities        = ActivationFunction('softmax').forward(tensor(logits))
    grad_probabilities   = ObjectiveFunction('categorical_crossentropy').backward(probabilities, tensor(targets))
    grad_logits          = ActivationFunction('softmax').backward(tensor(logits), grad_probabilities)

    np.testing.assert_allclose(to_np(grad_logits), (to_np(probabilities) - targets) / BATCH, rtol = 1e-10, atol = 1e-12)


def test_loss_values_of_the_defined_reductions():
    # hand-computed from the definitions: mean over samples of the sum over classes
    p = np.array([[0.2, 0.8], [0.6, 0.4]])
    t = np.array([[0., 1.], [1., 0.]])

    expected_cce = (-np.log(0.8) - np.log(0.6)) / 2
    expected_bce = ((-np.log(0.8) - np.log(0.8)) + (-np.log(0.6) - np.log(0.6))) / 2

    assert float(to_np(ObjectiveFunction('cce').forward(tensor(p), tensor(t)))) == pytest.approx(expected_cce, abs = 1e-12)
    assert float(to_np(ObjectiveFunction('bce').forward(tensor(p), tensor(t)))) == pytest.approx(expected_bce, abs = 1e-12)

    # sample 0: classes 0 -> max(0, 3 - 1 + 1) = 3 ; sample 1: class 1 -> max(0, 0 - 2 + 1) = 0
    scores = np.array([[3., 1.], [2., 0.]])
    target = np.array([[0., 1.], [1., 0.]])
    assert float(to_np(ObjectiveFunction('hinge').forward(tensor(scores), tensor(target)))) == pytest.approx((3 + 0) / 2, abs = 1e-12)
