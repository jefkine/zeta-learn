# -*- coding: utf-8 -*-
"""REFAC-003 AC-17: same numbers as before the task.

The expected values are in recorded_cd5a1c6.npz, written by generate_recorded_numbers.py from the
tree at commit cd5a1c6 (public interface of REFAC-002 only). See section 11 of the spec: this is the
one place where expected values come from running existing code, because the requirement is "same
results as before"."""

import os

import numpy as np
import pytest

import refac003_scenarios as scenarios
from refac003_common import HERE

RECORDED = os.path.join(HERE, 'recorded_cd5a1c6.npz')


@pytest.fixture(scope = 'module')
def recorded():
    assert os.path.isfile(RECORDED), 'recorded numbers are missing'
    with np.load(RECORDED) as data:
        values = {key: data[key] for key in data.files}
    assert str(values['meta/git_sha']).startswith('cd5a1c6')
    return values


@pytest.fixture(scope = 'module')
def current():
    results = scenarios.recorded_scenarios()
    results.update(scenarios.split_arrays())
    return results


@pytest.mark.parametrize('prefix', ['cnn', 'gru', 'mlp'])
def test_ac17_losses_and_parameters_equal_recorded_values(recorded, current, prefix):
    """AC-17: after np.random.seed(0), three batches on fixed data give losses, accuracies, parameters
    and predictions equal within 1e-9 to the values recorded at cd5a1c6."""
    keys = sorted(k for k in recorded if k.startswith(prefix + '/'))
    assert keys and '{}/loss'.format(prefix) in keys
    assert sorted(k for k in current if k.startswith(prefix + '/')) == keys
    worst = {}
    for key in keys:
        assert current[key].shape == recorded[key].shape, key
        worst[key] = float(np.max(np.abs(current[key] - recorded[key])))
    bad = {k: v for k, v in worst.items() if v > 1e-9}
    assert not bad, bad


def test_ac17_recorded_data_is_meaningful(recorded):
    """Guard: the recorded losses are finite, distinct per batch, and parameters were recorded."""
    for prefix in ('cnn', 'gru', 'mlp'):
        loss = recorded['{}/loss'.format(prefix)]
        assert loss.shape == (3,) and np.all(np.isfinite(loss)) and len(set(loss.tolist())) == 3
        assert len([k for k in recorded if k.startswith(prefix + '/param/')]) >= 4


def test_ac17_train_test_split_seed_5_is_unchanged(recorded, current):
    """AC-17: train_test_split(random_seed = 5) returns the same split as at cd5a1c6."""
    for key in ('split/x_train', 'split/x_test', 'split/y_train', 'split/y_test'):
        assert np.array_equal(current[key], recorded[key]), key


def test_ac17_split_matches_the_value_pinned_by_the_unit_suite():
    """AC-17: the literal split of tests/unit/test_slice_c_seeds.py (a value from before REFAC-002)."""
    from ztlearn.utils import train_test_split
    x = np.arange(10).reshape(10, 1)
    x_train, x_test, y_train, _ = train_test_split(x, np.arange(10), test_size = 0.3, random_seed = 5)
    assert x_train[:, 0].tolist() == [9, 5, 2, 4, 7, 1, 0]
    assert x_test[:, 0].tolist() == [8, 6, 3]
