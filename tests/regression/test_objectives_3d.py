# -*- coding: utf-8 -*-
"""Regression: for 3-D predictions (batch, time, classes) the value of an objective's forward must be the function
its backward differentiates. Checked in manual mode with central finite differences of forward against backward;
2-D values are pinned to hand-computed numbers so that they stay as they were."""

import importlib.util
import os

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.objectives import ObjectiveFunction

NAMES = ['huber', 'huber_loss', 'kld', 'kullback_leibler_divergence', 'mse', 'mean_squared_error', 'hld',
         'hellinger_distance', 'bce', 'binary_crossentropy', 'cce', 'categorical_crossentropy']

OLD_MODULE = os.path.join(os.path.dirname(__file__), 'data', 'objectives_aba47bc.py')


def finite_differences(fn, x, h = 1e-6):
    grad = np.zeros_like(x)
    for index in np.ndindex(*x.shape):
        up, down = x.copy(), x.copy()
        up[index]   += h
        down[index] -= h
        grad[index] = (fn(up) - fn(down)) / (2 * h)
    return grad


def data_3d():
    rng     = np.random.RandomState(33)
    preds   = rng.uniform(0.05, 0.95, (4, 3, 5))
    targets = np.eye(5)[rng.randint(0, 5, (4, 3))]
    return preds, targets


def check_3d(obj):
    preds, targets = data_3d()
    targets_b      = B.asarray(targets, 'float64')
    expected       = B.to_numpy(obj.backward(B.asarray(preds, 'float64'), targets_b, 'float64'))
    numeric        = finite_differences(lambda p: float(obj.forward(B.asarray(p, 'float64'), targets_b, 'float64')), preds)
    assert np.allclose(numeric, expected, rtol = 0, atol = 1e-6), np.max(np.abs(numeric - expected))


@pytest.mark.parametrize('name', NAMES)
def test_3d_forward_is_the_function_backward_differentiates(name):
    check_3d(ObjectiveFunction(name))


def test_3d_categorical_cross_entropy_of_commit_aba47bc_was_wrong():
    spec = importlib.util.spec_from_file_location('objectives_aba47bc', OLD_MODULE)
    old  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    with pytest.raises(AssertionError):
        check_3d(old.ObjectiveFunction('cce'))


def test_2d_values_are_unchanged():
    preds   = B.asarray(np.array([[0.2, 0.8], [0.6, 0.4]]), 'float64')
    targets = B.asarray(np.array([[0., 1.], [1., 0.]]), 'float64')
    # hand calculation: per sample sum over classes, then mean over the batch
    expected = {
        'mse'  : 0.5 * np.mean([0.04 + 0.04, 0.16 + 0.16]),
        'cce'  : np.mean([-np.log(0.8), -np.log(0.6)]),
        'bce'  : np.mean([-(np.log(0.8) + np.log(0.8)), -(np.log(0.6) + np.log(0.6))]),
        'hld'  : np.mean([(np.sqrt(0.2) ** 2 + (np.sqrt(0.8) - 1) ** 2), ((np.sqrt(0.6) - 1) ** 2 + 0.4)]) / np.sqrt(2),
        'huber': np.mean([0.5 * (0.04 + 0.04), 0.5 * (0.16 + 0.16)]),
    }
    for name, value in expected.items():
        assert np.isclose(float(ObjectiveFunction(name).forward(preds, targets, 'float64')), value, rtol = 1e-12), name
