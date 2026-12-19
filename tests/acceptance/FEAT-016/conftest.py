# -*- coding: utf-8 -*-
"""FEAT-016 acceptance tests: path set-up. Library modules (and torch) are imported inside tests, so that a missing feature does not stop the collection.
The backend, the differentiation mode and the floatx of both backends are restored after every test."""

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
