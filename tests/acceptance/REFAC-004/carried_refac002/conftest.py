# -*- coding: utf-8 -*-
"""Carried REFAC-002 suite: substitution S2. Every carried test runs with floatx 'float64' (the
tolerances were written for float64) and the previous setting is restored afterwards."""

import pytest


@pytest.fixture(autouse = True)
def carried_floatx_float64():
    from ztlearn import backend
    before = backend.floatx()
    backend.set_floatx('float64')
    try:
        yield
    finally:
        backend.set_floatx(before)
