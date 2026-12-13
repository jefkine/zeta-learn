# -*- coding: utf-8 -*-
"""Pytest plugin of the REFAC-009 acceptance tests (loaded with `-p b9plugin`, PYTHONPATH containing this folder).

It records, per test, which backend was active at the start and at the end of the call phase, which backend is active
after the teardown, and whether the test uses the fixture `numpy_only`. The file named in B9_OUT receives one JSON
document at the end of the session (also with `--collect-only`, where only the numpy-only flags are known). Nothing in
tests/unit or tests/regression is edited."""

import json
import os

import pytest

_records = {}


def _backend():
    from ztlearn import backend as B
    return B.get_backend()


def pytest_collection_modifyitems(items):
    for item in items:
        _records[item.nodeid] = {'numpy_only': 'numpy_only' in item.fixturenames}


@pytest.hookimpl(hookwrapper = True)
def pytest_runtest_call(item):
    rec = _records.setdefault(item.nodeid, {'numpy_only': 'numpy_only' in item.fixturenames})
    rec['call_start'] = _backend()
    yield
    rec['call_end'] = _backend()


@pytest.hookimpl(trylast = True)
def pytest_runtest_logfinish(nodeid, location):
    _records.setdefault(nodeid, {})['after'] = _backend()


def pytest_sessionfinish(session, exitstatus):
    path = os.environ.get('B9_OUT')
    if path:
        with open(path, 'w') as f:
            json.dump(_records, f)
