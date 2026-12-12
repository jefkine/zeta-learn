# -*- coding: utf-8 -*-
"""REFAC-003 acceptance tests: path set-up and shared fixtures.

pytest.ini uses --import-mode=importlib, which does not put this folder on sys.path, so the
shared module `carried003_scenarios` is made importable here. `ztlearn.backend` is never imported
at module level in this directory: it does not exist before the task is implemented, and one
missing module must not stop collection of the whole directory."""

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))

if HERE not in sys.path:
    sys.path.insert(0, HERE)


@pytest.fixture(autouse = True)
def carried_floatx_float64():
    """ REFAC-004 substitution S2: every carried test runs in float64, the setting is restored """
    from ztlearn import backend
    before = backend.floatx()
    backend.set_floatx('float64')
    try:
        yield
    finally:
        backend.set_floatx(before)


@pytest.fixture
def B():
    """ the backend package, imported on use """
    from ztlearn import backend
    return backend


@pytest.fixture
def restore_floatx():
    """ floatx is process wide state: restore it whatever the test did """
    from ztlearn import backend
    before = backend.floatx()
    try:
        yield backend
    finally:
        backend.set_floatx(before)
