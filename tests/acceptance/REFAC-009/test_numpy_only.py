# -*- coding: utf-8 -*-
"""REFAC-009 AC-05, AC-06, AC-07: the numpy_only fixture, which backend each test really ran on, and static scans.

AC-05 and AC-06 use the plugin b9plugin (supplied here) to see the fixtures of every collected test and the backend of
the call phase. AC-07 and the syntax-tree part of AC-05 are static and fast."""

import ast
import json
import os
import re

import pytest

import b9common as common

UNIT       = os.path.join(common.ROOT, 'tests', 'unit')
REGRESSION = os.path.join(common.ROOT, 'tests', 'regression')


def py_files():
    out = []
    for base in (UNIT, REGRESSION):
        for dirpath, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if d != '__pycache__']
            out += [os.path.join(dirpath, f) for f in files if f.endswith('.py')]
    return sorted(out)


def rel(p):
    return os.path.relpath(p, common.ROOT)


# ------------------------------------------------------------------ AC-05 (static)

def called_names(tree):
    """ (name, lineno, enclosing function names) of every call whose function name is set_backend or get_backend """
    found = []

    def visit(node, stack):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            stack = stack + [node.name]
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else None)
            if name in ('set_backend', 'get_backend'):
                found.append((name, node.lineno, tuple(stack)))
        for child in ast.iter_child_nodes(node):
            visit(child, stack)

    visit(tree, [])
    return found


def test_ac05_fixture_numpy_only_exists_in_unit_conftest():
    """AC-05: tests/unit/conftest.py defines a pytest fixture named numpy_only."""
    path = os.path.join(UNIT, 'conftest.py')
    tree = ast.parse(open(path).read())
    fns = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'numpy_only']
    assert fns, 'no function numpy_only in tests/unit/conftest.py'
    assert any('fixture' in ast.dump(d) for d in fns[0].decorator_list), 'numpy_only is not decorated as a fixture'


def test_ac05_set_backend_only_inside_the_fixture_and_no_get_backend_elsewhere():
    """AC-05: no call of set_backend under tests/unit or tests/regression except in the numpy_only fixture of
    tests/unit/conftest.py; no call of get_backend either (the fixture may use it to remember the backend it restores,
    see the spec gap in the report)."""
    bad = []
    for path in py_files():
        for name, line, stack in called_names(ast.parse(open(path).read())):
            if rel(path) == os.path.join('tests', 'unit', 'conftest.py') and 'numpy_only' in stack:
                continue
            bad.append('{}:{} {}'.format(rel(path), line, name))
    assert not bad, bad


def test_ac05_fixture_is_the_one_that_sets_numpy():
    """AC-05 / FR-03: the fixture calls set_backend('numpy')."""
    path = os.path.join(UNIT, 'conftest.py')
    calls = [c for c in called_names(ast.parse(open(path).read())) if 'numpy_only' in c[2] and c[0] == 'set_backend']
    assert calls, 'numpy_only does not call set_backend'
    assert "set_backend('numpy')" in open(path).read().replace('"', "'").replace(' (', '(')


# ------------------------------------------------------------------ AC-05, AC-06 (plugin runs)

_runs = {}


def plugin_run(tmp_path_factory, config, collect_only):
    key = (config, collect_only)
    if key not in _runs:
        out = str(tmp_path_factory.mktemp('b9') / 'records.json')
        extra = ['-p', 'b9plugin'] + (['--collect-only'] if collect_only else [])
        env = dict(common.CONFIGS[config])
        env['B9_OUT'] = out
        proc = common.run(common.pytest_cmd(common.TARGETS, extra), extra_env = env,
                          pythonpath = [common.ROOT, common.HERE])
        records = json.load(open(out)) if os.path.exists(out) else {}
        _runs[key] = (proc, records)
    return _runs[key]


@pytest.mark.slow
def test_ac05_at_most_50_tests_use_numpy_only_and_every_file_is_listed(tmp_path_factory):
    """AC-05: at most 50 collected tests use numpy_only; tests/unit/NUMPY_ONLY.md names every file with such a test."""
    proc, records = plugin_run(tmp_path_factory, 'numpy', True)
    assert records, proc.stdout[-2000:] + proc.stderr[-2000:]
    users = sorted(k for k, v in records.items() if v.get('numpy_only'))
    assert len(users) <= 50, len(users)
    md_path = os.path.join(UNIT, 'NUMPY_ONLY.md')
    assert os.path.exists(md_path), 'tests/unit/NUMPY_ONLY.md does not exist'
    md = open(md_path).read()
    files = sorted({u.split('::')[0] for u in users})
    unlisted = [f for f in files if os.path.basename(f) not in md]
    assert not unlisted, unlisted


@pytest.mark.slow
def test_ac06_backend_during_each_test_on_torch(tmp_path_factory):
    """AC-06: with ZTLEARN_BACKEND=torch a test that does not use numpy_only runs on 'torch'; one that uses it runs on
    'numpy' and the backend is 'torch' again afterwards; at least 318 of the 368 stored ids run on 'torch'."""
    proc, records = plugin_run(tmp_path_factory, 'torch', False)
    assert records, proc.stdout[-2000:] + proc.stderr[-2000:]
    stored = common.stored_ids()
    missing = [i for i in stored if i not in records or 'call_start' not in records[i]]
    assert not missing, missing[:10]
    wrong = []
    on_torch = 0
    for tid, rec in records.items():
        if rec.get('numpy_only'):
            if not (rec['call_start'] == 'numpy' and rec['call_end'] == 'numpy' and rec.get('after') == 'torch'):
                wrong.append((tid, rec))
        else:
            if not (rec['call_start'] == 'torch' and rec['call_end'] == 'torch' and rec.get('after') == 'torch'):
                wrong.append((tid, rec))
            elif tid in stored:
                on_torch += 1
    assert not wrong, wrong[:10]
    assert on_torch >= 318, on_torch


# ------------------------------------------------------------------ AC-07 (static)

def test_ac07_no_file_imports_torch():
    """AC-07: no file under tests/unit or tests/regression imports torch."""
    bad = []
    for path in py_files():
        src = open(path).read()
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Import) and any(a.name.split('.')[0] == 'torch' for a in node.names):
                bad.append(rel(path))
            if isinstance(node, ast.ImportFrom) and (node.module or '').split('.')[0] == 'torch':
                bad.append(rel(path))
        if re.search(r"(import_module|__import__)\(\s*['\"]torch", src):
            bad.append(rel(path))
    assert not bad, bad


@pytest.mark.parametrize('word', ['skip', 'xfail', 'filterwarnings'])
def test_ac07_no_file_contains(word):
    """AC-07: no file under tests/unit or tests/regression contains the text skip, xfail or filterwarnings."""
    bad = [rel(p) for p in py_files() if word in open(p).read()]
    assert not bad, bad
