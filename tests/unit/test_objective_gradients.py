# -*- coding: utf-8 -*-

"""
Finite-difference test of the derivative of every objective class.

Convention checked. The trainer reports np.mean(loss) and hands the derivative straight to
the backward pass, so the derivative is the gradient of the loss summed over the batch:
for a batch of N samples it must equal N times the numerical gradient of the reported
mean loss with respect to the predictions.

CategoricalCrossEntropy.derivative returns predictions - targets, which is the gradient
with respect to the logits of a preceding softmax. Its test differentiates the mean loss
of softmax(logits) with respect to the logits and compares with N times that gradient.
"""

import numpy as np
import pytest

from gradcheck import numerical_gradient, assert_gradients_close

from ztlearn.objectives import ObjectiveFunction

SEED  = 7
BATCH = 4
CLASS = 3

# class name -> a registry key of that class
KEYS = {cls.__name__: key for key, cls in ObjectiveFunction._functions.items()}

# Strict expected failures. Each entry was run and seen to fail; see KNOWN_FAILURES.md.
XFAIL = {
    'HingeLoss'          : 'UNLISTED: HingeLoss reports the margin total divided by the class count, and its derivative counts the correct class among the violated margins (objectives.py:173, 192).',
    'BinaryCrossEntropy' : 'UNLISTED: BinaryCrossEntropy sums over the batch axis and averages over the stacked pair, so the loss is 1/(2 * classes) of the sum its derivative differentiates (objectives.py:248-255).',
    'KLDivergence'       : 'UNLISTED: KLDivergence.derivative is not the derivative of its loss (objectives.py:408-410).',
    'HuberLoss'          : 'UNLISTED: HuberLoss.derivative returns one scalar, the sum over all elements, instead of an array shaped like the predictions (objectives.py:483).'
}


def softmax(logits):
    shifted = np.exp(logits - np.max(logits, axis = 1, keepdims = True))
    return shifted / np.sum(shifted, axis = 1, keepdims = True)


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


def logits_pair(rng):
    return rng.randn(BATCH, CLASS), one_hot_targets(rng)


# class name -> (data generator, map from the differentiated array to the predictions)
CASES = {
    'MeanSquaredError'        : (normal_pair,      lambda x: x),
    'HellingerDistance'       : (probability_pair, lambda x: x),
    'HingeLoss'               : (hinge_pair,       lambda x: x),
    'BinaryCrossEntropy'      : (binary_pair,      lambda x: x),
    'CategoricalCrossEntropy' : (logits_pair,      softmax),
    'KLDivergence'            : (probability_pair, lambda x: x),
    'HuberLoss'               : (huber_pair,       lambda x: x)
}

PARAMS = [pytest.param(name, id = name,
                       marks = [pytest.mark.xfail(strict = True, reason = XFAIL[name])] if name in XFAIL else [])
          for name in sorted(KEYS)]


def test_every_objective_class_has_a_case():
    assert sorted(CASES) == sorted(KEYS)


@pytest.mark.parametrize('name', PARAMS)
def test_derivative(name):
    make_data, to_predictions = CASES[name]

    rng                = np.random.RandomState(SEED)
    differentiated, targets = make_data(rng)
    objective          = ObjectiveFunction(KEYS[name])

    def mean_loss():
        return float(np.mean(objective.forward(to_predictions(differentiated), targets)))

    numeric  = numerical_gradient(mean_loss, differentiated)
    analytic = objective.backward(to_predictions(differentiated), targets)

    assert_gradients_close(analytic, BATCH * numeric)
