# -*- coding: utf-8 -*-
"""REFAC-005 acceptance tests: path set-up and shared fixtures.

pytest.ini uses --import-mode=importlib, which does not put this folder on sys.path, so the shared
module `r5common` is made importable here. Library modules are imported on use, so that one missing
feature does not stop the collection of the whole directory. Tests that change floatx or seed restore
the previous state (the seed cannot be read back, so the generator is reseeded from the operating
system afterwards)."""

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))

if HERE not in sys.path:
    sys.path.insert(0, HERE)


@pytest.fixture
def B():
    """ the backend package, imported on use """
    from ztlearn import backend
    return backend


@pytest.fixture
def floatx_state():
    """ lets a test change floatx freely; the previous setting is restored afterwards """
    from ztlearn import backend
    before = backend.floatx()
    try:
        yield backend
    finally:
        backend.set_floatx(before)


@pytest.fixture(autouse = True)
def float32_and_reseed():
    """ every test starts under float32 and the generator is reseeded from the OS afterwards """
    from ztlearn import backend
    before = backend.floatx()
    backend.set_floatx('float32')
    try:
        yield
    finally:
        backend.set_floatx(before)
        if hasattr(backend, 'seed'):
            backend.seed(None)
