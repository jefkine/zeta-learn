# -*- coding: utf-8 -*-
"""FEAT-004 acceptance tests: path set-up and shared fixtures. Library modules (and torch) are imported inside tests, so that
a missing feature does not stop the collection. Every test starts on float32; the backend, the differentiation mode and the
floatx of both backends are restored afterwards."""

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))

if HERE not in sys.path:
    sys.path.insert(0, HERE)


# Names that a later task adds to the objective registry (FEAT-016: the masked sparse objective), with the human's approval at that task's Gate A.
# This suite specifies the registry of 30df9ec (15 earlier names + the two sparse names), so it sees the registry without them.
LATER_OBJECTIVE_NAMES = ('masked_sparse_categorical_crossentropy', 'masked_scce')


@pytest.fixture(autouse = True)
def registry_without_later_names(monkeypatch):
    from ztlearn.objectives import ObjectiveFunction
    monkeypatch.setattr(ObjectiveFunction, '_functions', {k: v for k, v in ObjectiveFunction._functions.items() if k not in LATER_OBJECTIVE_NAMES})
    yield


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
