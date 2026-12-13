# -*- coding: utf-8 -*-
"""REFAC-008 acceptance tests: path set-up and shared fixtures.

pytest.ini uses --import-mode=importlib, which does not put this folder on sys.path, so the shared module
`t8common` is made importable here. Library modules (and torch) are imported inside tests and fixtures, so that a
missing torch backend does not stop the collection. Every test starts on the backend it found under float32; the
backend, the differentiation mode, the floatx of both backends and both generators are restored afterwards (the seed
cannot be read back, so the generators are reseeded from the operating system)."""

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))

if HERE not in sys.path:
    sys.path.insert(0, HERE)


@pytest.fixture(autouse = True)
def restore_global_state():
    from ztlearn import backend as B
    backend_before = B.get_backend()
    mode_before    = B.get_differentiation()
    floatx_before  = B.floatx()
    B.set_floatx('float32')
    try:
        yield
    finally:
        # each backend keeps its own floatx and generator: put both in the default state
        for name in ('torch', 'numpy'):
            try:
                B.set_backend(name)
            except (ImportError, ValueError):
                continue
            B.set_floatx('float32')
            B.seed(None)
        B.set_backend(backend_before)
        B.set_floatx(floatx_before)
        B.set_differentiation(mode_before)


@pytest.fixture
def numpy_ref():
    """ the numpy backend module itself: the reference for values """
    from ztlearn.backend import numpy_backend
    return numpy_backend


@pytest.fixture
def tb():
    """ the backend package with the torch backend active (float32). the backend is restored by restore_global_state """
    from ztlearn import backend as B
    B.set_backend('torch')
    B.set_floatx('float32')
    return B


@pytest.fixture
def tb64(tb):
    tb.set_floatx('float64')
    return tb
