# -*- coding: utf-8 -*-
"""FEAT-002 AC-14: the three changed locked tests of section 7.

The REFAC-008 table and the two list tests are loaded from their own files with importlib (the real modules, not copies), so
the checks below run the real functions: the guard `test_ac04_guard_every_function_has_a_case_or_a_reason` is called as it is,
and the REFAC-010 / FEAT-001 list tests are called as they are with `importlib.import_module` patched to hand them a stand-in
backend module whose __all__ is a perturbed copy of the stored list."""

import hashlib
import importlib
import importlib.util
import json
import os
import sys
import types

import pytest

import f2common as common

ROOT = common.ROOT

STORED_SHA256 = '88e0e3fcc57791139857ba55b5f42dbd5178b046bf81e836d0e4952641101d69'   # both stored JSON files of REFAC-010 and FEAT-001, unchanged


def load(relative, name):
    path   = os.path.join(ROOT, relative)
    folder = os.path.dirname(path)
    sys.path.insert(0, folder)
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod  = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(folder)
    return mod


@pytest.fixture(scope = 'module')
def table():
    return load('tests/acceptance/REFAC-008/test_functions.py', 'feat002_view_of_refac008_test_functions')


@pytest.fixture(scope = 'module')
def stored_cases():
    with open(os.path.join(common.HERE, 'refac008_cases_cf4503e.json')) as f:
        return json.load(f)


# ------------------------------------------------------------------ REFAC-008

def test_ac14_every_new_function_has_cases_of_every_dtype_group_shape_and_argument_form(table):
    """AC-14: the REFAC-008 table has cases for each of the seven functions: float32, float64, int64 and bool; 0-d and empty arrays for sin, cos, erf; empty for the others; and the keyword forms k, axis, descending."""
    by_name = {}
    for cid, name, args, kwargs in table.CASES:
        by_name.setdefault(name, []).append((cid, args, kwargs))
    for name in common.NEW:
        assert name in by_name, '{} has no case'.format(name)
        ids = ' '.join(c[0] for c in by_name[name])
        for dt in ('float32', 'float64', 'int64', 'bool'):
            assert dt in ids, (name, dt)
        assert 'empty' in ids, name
    for name in ('sin', 'cos', 'erf'):
        assert '0d' in ' '.join(c[0] for c in by_name[name])
    assert any('k' in c[2] for c in by_name['tril'])
    assert any('axis' in c[2] for c in by_name['cumsum']) and any('axis' in c[2] for c in by_name['take_along_axis'])
    assert any('descending' in c[2] for c in by_name['argsort'])
    assert any(len(c[1]) >= 2 for c in by_name['tril']) and any(len(c[1]) >= 2 for c in by_name['cumsum'])


def test_ac14_the_guard_passes_with_nothing_new_in_the_exclusion_list(table, stored_cases):
    """AC-14: the real guard test of REFAC-008 passes, EXCLUDED has exactly the keys it had at cf4503e, and none of the seven names is in it."""
    table.test_ac04_guard_every_function_has_a_case_or_a_reason()
    assert sorted(table.EXCLUDED) == stored_cases['excluded']
    assert not set(common.NEW) & set(table.EXCLUDED)


def test_ac14_no_existing_case_changed_and_every_new_case_is_for_a_new_function(table, stored_cases):
    """AC-14: every case id of cf4503e is still in the table with the same function name, arguments and keyword arguments (digest); every other case is for one of the seven functions; ids are unique."""
    from gen_stored import digest
    ids = [c[0] for c in table.CASES]
    assert len(ids) == len(set(ids))
    current = {cid: (name, digest([name, args, kwargs])) for cid, name, args, kwargs in table.CASES}
    changed = [cid for cid, rec in stored_cases['cases'].items() if current.get(cid) != (rec['name'], rec['digest'])]
    assert not changed, changed[:10]
    added = [(cid, current[cid][0]) for cid in current if cid not in stored_cases['cases']]
    assert added and all(name in common.NEW for _, name in added), [a for a in added if a[1] not in common.NEW][:10]


def test_ac14_the_new_cases_evaluate_on_the_numpy_backend(table):
    """AC-14: every new case runs on the numpy backend (the table's reference) without error and, for the integer-valued functions, gives int64 or the input dtype as the spec says (the table's own evaluation test requires this)."""
    from ztlearn.backend import numpy_backend as NB
    failures = []
    for cid, name, args, kwargs in table.CASES:
        if name not in common.NEW:
            continue
        try:
            out = getattr(NB, name)(*[a.copy() if hasattr(a, 'copy') else a for a in args], **kwargs)
            if name == 'argsort':
                assert str(out.dtype) == 'int64'
        except Exception as error:
            failures.append((cid, repr(error)[:100]))
    assert not failures, failures[:5]


# ------------------------------------------------------------------ REFAC-010 and FEAT-001

LIST_TESTS = [
    ('tests/acceptance/REFAC-010/test_static_docs.py', 'feat002_view_of_refac010_static_docs', 'test_ac12_backend_all_lists_are_unchanged', 'backend_all_e2a2e47.json'),
    ('tests/acceptance/FEAT-001/test_static_docs.py', 'feat002_view_of_feat001_static_docs', 'test_ac15_backend_all_lists_are_unchanged', 'backend_all_1682a61.json'),
]
LIST_IDS = ['REFAC-010', 'FEAT-001']


def stored_names():
    with open(os.path.join(common.HERE, 'backend_all_cf4503e.json')) as f:
        return json.load(f)['numpy']


def perturbations():
    S = stored_names()
    moved_first, moved_last = S[1:] + S[:1], S[-1:] + S[:-1]
    swapped = list(S)
    swapped[3], swapped[4] = swapped[4], swapped[3]
    renamed = list(S)
    renamed[10] = 'a_different_name'
    passing = {
        'identical'         : list(S),
        'names-appended'    : S + ['new_a', 'new_b'],
        'names-prepended'   : ['new_a'] + S,
        'names-in-the-middle': S[:50] + ['new_a', 'new_b'] + S[50:],
        'seven-new-names'   : S[:40] + common.NEW + S[40:],
    }
    failing = {
        'first-removed'     : S[1:],
        'middle-removed'    : S[:60] + S[61:],
        'last-removed'      : S[:-1],
        'renamed'           : renamed,
        'renamed-and-added' : renamed + ['new_a'],
        'adjacent-swapped'  : swapped,
        'first-moved-to-end': moved_first,
        'last-moved-to-front': moved_last,
        'reversed'          : S[::-1],
        'existing-duplicated': S + [S[0]],
    }
    return passing, failing


def call_with_all(mod, test_name, backend, names, monkeypatch):
    real = importlib.import_module

    def fake(name, package = None):
        if name == 'ztlearn.backend.{}_backend'.format(backend):
            return types.SimpleNamespace(__all__ = list(names))
        return real(name, package)
    monkeypatch.setattr(importlib, 'import_module', fake)
    try:
        getattr(mod, test_name)(backend)
    finally:
        monkeypatch.setattr(importlib, 'import_module', real)


@pytest.mark.parametrize('path, modname, test_name, stored_file', LIST_TESTS, ids = LIST_IDS)
def test_ac14_the_stored_files_are_unchanged(path, modname, test_name, stored_file):
    """AC-14: the stored JSON file of each of the two suites is byte-identical to the one at cf4503e (sha256)."""
    with open(os.path.join(ROOT, os.path.dirname(path), stored_file), 'rb') as f:
        assert hashlib.sha256(f.read()).hexdigest() == STORED_SHA256


@pytest.mark.parametrize('path, modname, test_name, stored_file', LIST_TESTS, ids = LIST_IDS)
def test_ac14_the_list_tests_pass_on_the_current_lists(path, modname, test_name, stored_file):
    """AC-14: the real list test of REFAC-010 and of FEAT-001 passes on the current __all__ lists of both backends (now, with nothing added, and after the implementation)."""
    mod = load(path, modname)
    for backend in common.BACKENDS:
        common.need(backend)
        getattr(mod, test_name)(backend)


@pytest.mark.parametrize('path, modname, test_name, stored_file', LIST_TESTS, ids = LIST_IDS)
def test_ac14_the_list_tests_accept_added_names_in_any_position(path, modname, test_name, stored_file, monkeypatch):
    """AC-14: on perturbed copies of the stored list with new names added anywhere (the order of the stored names kept) the real list test passes."""
    mod = load(path, modname)
    passing, _ = perturbations()
    for label, names in passing.items():
        call_with_all(mod, test_name, 'numpy', names, monkeypatch)


@pytest.mark.parametrize('path, modname, test_name, stored_file', LIST_TESTS, ids = LIST_IDS)
def test_ac14_the_list_tests_fail_when_a_stored_name_is_removed_renamed_or_moved(path, modname, test_name, stored_file, monkeypatch):
    """AC-14: on perturbed copies of the stored list in which a stored name is removed, renamed or moved (or one is duplicated) the real list test fails with an AssertionError."""
    mod = load(path, modname)
    _, failing = perturbations()
    survivors = []
    for label, names in failing.items():
        try:
            call_with_all(mod, test_name, 'numpy', names, monkeypatch)
        except AssertionError:
            continue
        survivors.append(label)
    assert not survivors, 'the list test accepted: {}'.format(survivors)


@pytest.mark.parametrize('path, modname, test_name, stored_file', LIST_TESTS, ids = LIST_IDS)
def test_ac14_the_docstrings_say_what_the_test_checks_now(path, modname, test_name, stored_file):
    """AC-14: the docstring of each changed list test says that names not in the stored copy are removed before the comparison and that order counts."""
    doc = (getattr(load(path, modname), test_name).__doc__ or '').lower()
    assert 'not in the stored' in doc and 'removed' in doc and 'same order' in doc
