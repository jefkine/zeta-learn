# -*- coding: utf-8 -*-
"""REFAC-003 AC-15: the read-only run.

Every function of ztlearn.backend is wrapped so that each array it returns (also inside returned
tuples and lists, such as the cache of a primitive) is marked read-only, and iadd / isub / imul are
replaced by versions that return a new array. A model that writes into an array it got from the
backend then raises numpy's "read-only" error. Losses, predictions and final parameter values must
equal those of the same seeded run without the wrapping within 1e-10."""

import functools
import re

import numpy as np
import pytest

import carried003_scenarios as scenarios

MISSING = object()


def inplace_group():
    """ names listed under the '# in-place-or-return' comment of numpy_backend.__all__ """
    import ztlearn.backend.numpy_backend as nb
    with open(nb.__file__, encoding = 'utf-8') as f:
        text = f.read()
    m = re.search(r'#\s*in-place-or-return[^\n]*\n(.*?)\n\s*\n', text, re.S)
    assert m, 'numpy_backend.__all__ has no "# in-place-or-return" group'
    return set(re.findall(r"'(\w+)'", m.group(1)))


INPLACE_GROUP = None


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

    global INPLACE_GROUP
    INPLACE_GROUP = inplace_group() | {'iadd', 'isub', 'imul'}
    replaced = {}
    for name in numpy_backend.__all__:
        original = getattr(B, name)
        if not callable(original):
            continue

        if name in INPLACE_GROUP:
            # REFAC-004 substitution S8: the in-place-or-return functions may write into their arguments.
            # They are the only functions allowed to; their array arguments are made writable first.
            def make(original = original):
                @functools.wraps(original)
                def wrapper(*args, **kwargs):
                    for a in list(args) + list(kwargs.values()):
                        if isinstance(a, np.ndarray):
                            a.flags.writeable = True
                    return freeze(original(*args, **kwargs))
                return wrapper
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
    """AC-15 harness check (S8): under the wrapping iadd returns x + y and may write into x."""
    undo = install_read_only_wrappers(B)
    try:
        x = np.ones(3)
        out = B.iadd(x, 1.0)
        assert np.array_equal(out, 2 * np.ones(3))
    finally:
        undo()
