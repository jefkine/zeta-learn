# -*- coding: utf-8 -*-

import os
import sys

# pytest.ini uses --import-mode=importlib, which does not put this folder on sys.path.
# the shared helpers (gradcheck, layer_adapter) are imported by plain module name.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import pytest


@pytest.fixture(autouse = True)
def _unit_tests_run_in_float64():
    """ the unit tests check values to float64 precision: run them with floatx set to float64 and restore it """
    from ztlearn import backend as B
    previous = B.floatx()
    B.set_floatx('float64')
    try:
        yield
    finally:
        B.set_floatx(previous)
