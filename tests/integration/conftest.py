# -*- coding: utf-8 -*-

import pytest


@pytest.fixture(autouse = True)
def _integration_tests_run_in_float64():
    """ the torch tests check values to float64 precision: run them with floatx set to float64 and restore it """
    from ztlearn import backend as B
    previous = B.floatx()
    B.set_floatx('float64')
    try:
        yield
    finally:
        B.set_floatx(previous)
