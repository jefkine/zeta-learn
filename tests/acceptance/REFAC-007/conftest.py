# -*- coding: utf-8 -*-
"""REFAC-007 acceptance tests: path set-up and shared fixtures. Library modules are imported inside tests so that
a missing feature does not stop collection. Mode and floatx are restored; the generator is reseeded from the OS."""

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
    mode_before   = backend.get_differentiation()
    backend.set_floatx('float32')
    try:
        yield
    finally:
        backend.set_differentiation(mode_before)
        backend.set_floatx(floatx_before)
        backend.seed(None)


@pytest.fixture
def f64():
    from ztlearn import backend
    backend.set_floatx('float64')
    yield backend
