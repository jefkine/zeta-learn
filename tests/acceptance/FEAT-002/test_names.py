# -*- coding: utf-8 -*-
"""FEAT-002 AC-01: the seven names, the lists, the signatures."""

import importlib
import inspect

import pytest

import f2common as common

EMPTY = inspect.Parameter.empty

SIGNATURES = {
    'sin'             : [('x', EMPTY)],
    'cos'             : [('x', EMPTY)],
    'erf'             : [('x', EMPTY)],
    'tril'            : [('x', EMPTY), ('k', 0)],
    'cumsum'          : [('x', EMPTY), ('axis', None)],
    'take_along_axis' : [('x', EMPTY), ('indices', EMPTY), ('axis', EMPTY)],
    'argsort'         : [('x', EMPTY), ('axis', -1), ('descending', False)],
}


def signature_of(fn):
    return [(p.name, p.default) for p in inspect.signature(fn).parameters.values()]


def test_ac01_the_lists_have_119_unique_names_and_the_same_set():
    """AC-01: each __all__ has 119 unique names, the same set on both backends, and contains the seven new names."""
    pytest.importorskip('torch')
    lists = {n: list(importlib.import_module('ztlearn.backend.{}_backend'.format(n)).__all__) for n in ('numpy', 'torch')}
    for name, names in lists.items():
        assert len(names) == 119 and len(set(names)) == 119, (name, len(names), len(set(names)))
        for new in common.NEW:
            assert new in names, (name, new)
    assert set(lists['numpy']) == set(lists['torch'])


@pytest.mark.parametrize('name', common.NEW)
@pytest.mark.parametrize('module', ['numpy', 'torch'])
def test_ac01_signatures_of_the_modules(module, name):
    """AC-01: argument names and defaults of each new function on each backend module are those of section 4 (inspect.signature)."""
    common.need(module)
    fn = getattr(importlib.import_module('ztlearn.backend.{}_backend'.format(module)), name, None)
    assert callable(fn), '{}_backend.{} does not exist yet'.format(module, name)
    assert signature_of(fn) == SIGNATURES[name]


@pytest.mark.parametrize('name', common.NEW)
@pytest.mark.parametrize('mode', ['manual', 'auto'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac01_callable_through_the_package_in_both_modes(backend_name, mode, name):
    """AC-01: B.<name> is callable on numpy and on torch in manual and in auto mode, with the signature of section 4."""
    B  = common.setup(backend_name, mode)
    fn = getattr(B, name, None)
    assert callable(fn), 'B.{} does not exist yet'.format(name)
    assert signature_of(fn) == SIGNATURES[name]
    import numpy as np
    x = np.array([[0.5, -1.0], [2.0, 0.25]])
    args = {'sin': (x,), 'cos': (x,), 'erf': (x,), 'tril': (x,), 'cumsum': (x,), 'take_along_axis': (x, np.array([[1], [0]]), 1), 'argsort': (x,)}[name]
    out = fn(*args)
    assert common.to_np(out).shape == {'take_along_axis': (2, 1), 'cumsum': (4,)}.get(name, (2, 2))


def test_ac01_take_along_axis_requires_axis():
    """AC-01: axis of take_along_axis is required (numpy's axis = None form is not offered): calling without it raises TypeError."""
    import numpy as np
    for backend_name in common.BACKENDS:
        B = common.setup(backend_name)
        with pytest.raises(TypeError):
            B.take_along_axis(np.ones((2, 2)), np.zeros((2, 1), dtype = np.int64))
