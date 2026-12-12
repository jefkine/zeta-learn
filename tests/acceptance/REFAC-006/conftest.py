# -*- coding: utf-8 -*-
"""REFAC-006 acceptance tests: path set-up and shared fixtures.

pytest.ini uses --import-mode=importlib, which does not put this folder on sys.path, so the shared
module `a6common` is made importable here. Library modules are imported on use (inside tests and
fixtures), so that one missing feature does not stop the collection of the whole directory. Every test
starts under float32 and the differentiation mode it found; the mode, floatx and the generator are
restored afterwards (the seed cannot be read back, so the generator is reseeded from the operating
system)."""

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))

if HERE not in sys.path:
    sys.path.insert(0, HERE)


@pytest.fixture(autouse = True)
def restore_global_state():
    from ztlearn import backend
    floatx_before = backend.floatx()
    has_mode      = hasattr(backend, 'get_differentiation') and hasattr(backend, 'set_differentiation')
    mode_before   = backend.get_differentiation() if has_mode else None
    backend.set_floatx('float32')
    try:
        yield
    finally:
        if has_mode:
            backend.set_differentiation(mode_before)
        backend.set_floatx(floatx_before)
        backend.seed(None)


@pytest.fixture
def f64():
    """ floatx float64 for the test (gradient comparisons run under float64) """
    from ztlearn import backend
    backend.set_floatx('float64')
    yield backend


@pytest.fixture
def B():
    from ztlearn import backend
    return backend
