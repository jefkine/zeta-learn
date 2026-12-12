# -*- coding: utf-8 -*-
"""REFAC-003 AC-15: the read-only run.

Every function of ztlearn.backend is wrapped so that each array it returns (also inside returned
tuples and lists, such as the cache of a primitive) is marked read-only, and iadd / isub / imul are
replaced by versions that return a new array. A model that writes into an array it got from the
backend then raises numpy's "read-only" error. Losses, predictions and final parameter values must
equal those of the same seeded run without the wrapping within 1e-10."""

import functools

import numpy as np
import pytest

import refac003_scenarios as scenarios

MISSING = object()


def freeze(value):
    if isinstance(value, np.ndarray):
        value.flags.writeable = False
    elif isinstance(value, (tuple, list)):
        for item in value:
            freeze(item)
    return value


def install_read_only_wrappers(B):
    """ replace the package attributes; returns an undo function """
    from ztlearn.backend import numpy_backend

    replaced = {}
    for name in numpy_backend.__all__:
        original = getattr(B, name)
        if not callable(original):
            continue

        if name in ('iadd', 'isub', 'imul'):
            op = {'iadd': np.add, 'isub': np.subtract, 'imul': np.multiply}[name]

            def make(op = op):
                def new_array(x, y):
                    return freeze(op(x, y))
                return new_array
            wrapper = make()
        else:
            def make(original = original):
                @functools.wraps(original)
                def wrapper(*args, **kwargs):
                    return freeze(original(*args, **kwargs))
                return wrapper
            wrapper = make()

        replaced[name] = vars(B).get(name, MISSING)
        setattr(B, name, wrapper)

    def undo():
        for name, old in replaced.items():
            if old is MISSING:
                delattr(B, name)
            else:
                setattr(B, name, old)

    return undo


def compare(plain, wrapped):
    assert sorted(plain) == sorted(wrapped)
    for key in plain:
        a, b = np.asarray(plain[key], dtype = float), np.asarray(wrapped[key], dtype = float)
        assert a.shape == b.shape, key
        assert np.all(np.isfinite(a)), 'non-finite values in the plain run: ' + key
        assert np.max(np.abs(a - b)) <= 1e-10 if a.size else True, key


@pytest.mark.parametrize('name', sorted(scenarios.READ_ONLY_SCENARIOS))
def test_ac15_read_only_run_equals_plain_run(B, name):
    """AC-15: one fit epoch and one predict complete with every backend result read-only, and give
    the same numbers as the unwrapped run."""
    scenario = scenarios.READ_ONLY_SCENARIOS[name]

    plain = scenario()

    undo = install_read_only_wrappers(B)
    try:
        # the wrapper really is in place: a result of the backend cannot be written to
        probe = B.zeros((2,))
        assert not probe.flags.writeable
        wrapped = scenario()
    finally:
        undo()

    assert B.zeros((2,)).flags.writeable
    compare(plain, wrapped)


def test_ac15_wrapper_replaces_in_place_functions(B):
    """AC-15 harness check: under the wrapping iadd returns a new array and leaves x unchanged."""
    undo = install_read_only_wrappers(B)
    try:
        x = np.ones(3)
        out = B.iadd(x, 1.0)
        assert out is not x and np.array_equal(x, np.ones(3)) and np.array_equal(out, 2 * np.ones(3))
    finally:
        undo()
