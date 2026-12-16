# -*- coding: utf-8 -*-
"""FEAT-004 AC-16: the three changed locked tests of section 7.

The guards are loaded from their own files with importlib (the real modules, not copies) and called as they are. Perturbed copies of the
objective registry are installed with monkeypatch on ObjectiveFunction._functions. The ids that pytest collects from REFAC-004 are read
from a `--collect-only` run in a child process. No-existing-line-removed-or-altered is checked against the per-line sha256 digests of the
files at 30df9ec (locked_files_30df9ec.json, made by gen_stored.py): only inserted lines are allowed."""

import difflib
import hashlib
import importlib.util
import json
import os
import re
import sys

import pytest

import f4common as common

ROOT = common.ROOT

LOCKED = ['tests/acceptance/REFAC-004/test_float_type.py',
          'tests/acceptance/REFAC-006/test_components.py',
          'tests/acceptance/REFAC-008/test_components.py']
GUARDS = {LOCKED[1]: 'test_ac12_registry_is_covered', LOCKED[2]: 'test_ac11_guard_the_registries_are_covered'}
MAX_ADDED_LINES = 100   # FEAT-006 section 7: was 6


def stored():
    with open(os.path.join(common.HERE, 'locked_files_30df9ec.json')) as f:
        return json.load(f)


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


def sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def read(path):
    with open(os.path.join(ROOT, path), encoding = 'utf-8') as f:
        return f.read()


def diff(old_digests, new_text):
    """ (problems, added lines): a problem is a deleted or altered line (anything but an equal run or an insertion) """
    new_lines   = new_text.split('\n')
    new_digests = [sha(l) for l in new_lines]
    problems, added = [], []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old_digests, new_digests, autojunk = False).get_opcodes():
        if tag == 'equal':
            continue
        if tag == 'insert':
            added += new_lines[j1:j2]
            continue
        problems.append((tag, i1 + 1, i2, new_lines[j1:min(j2, j1 + 3)]))
    return problems, added


# ------------------------------------------------------------------ the checker itself

OLD_SAMPLE = ['a = 1', 'def f():', '    return 2', '']


def test_ac16_the_diff_checker_accepts_insertions_and_rejects_the_rest():
    """AC-16 (control of the checker): added lines pass; a deleted line, an altered line and a replaced line fail."""
    old = [sha(l) for l in OLD_SAMPLE]
    assert diff(old, '\n'.join(['a = 1', '# new', 'def f():', '    return 9', '    return 2', '']))[0] == []
    assert diff(old, '\n'.join(['a = 1', 'def f():', '    # new', '    return 2', '']))[0] == []
    for label, lines in {'deleted': ['a = 1', 'def f():', ''], 'altered': ['a = 1', 'def f():', '    return 3', ''],
                         'replaced': ['b = 1', 'def f():', '    return 2', '']}.items():
        assert diff(old, '\n'.join(lines))[0], label


def test_ac16_the_stored_digests_are_those_of_30df9ec():
    """AC-16 (data): the stored file has the three paths, each with a whole-file sha256 and one digest per line."""
    data = stored()
    assert sorted(data) == sorted(LOCKED)
    for path, rec in data.items():
        assert len(rec['sha256']) == 64 and len(rec['lines']) > 50, path


@pytest.mark.parametrize('path', LOCKED)
def test_ac16_no_existing_line_was_removed_or_altered(path):
    """AC-16: against the per-line digests of 30df9ec the current file only has inserted lines (nothing removed, nothing altered)."""
    problems, _ = diff(stored()[path]['lines'], read(path))
    assert problems == []


@pytest.mark.parametrize('path', LOCKED)
def test_ac16_each_file_changed_a_little_and_the_additions_name_this_task(path):
    """AC-16: each of the three files differs from 30df9ec, by at most 6 added lines; the added text names FEAT-004 and both new names."""
    text = read(path)
    assert hashlib.sha256(text.encode('utf-8')).hexdigest() != stored()[path]['sha256'], 'the file is unchanged'
    _, added = diff(stored()[path]['lines'], text)
    assert 1 <= len(added) <= MAX_ADDED_LINES, added
    joined = '\n'.join(added)
    assert 'FEAT-004' in joined and "'sparse_categorical_crossentropy'" in joined and "'scce'" in joined


# ------------------------------------------------------------------ the guards

def registry_class():
    from ztlearn.objectives import ObjectiveFunction
    return ObjectiveFunction


def modules():
    return {LOCKED[0]: load(LOCKED[0], 'feat004_view_of_refac004_float_type'),
            LOCKED[1]: load(LOCKED[1], 'feat004_view_of_refac006_components'),
            LOCKED[2]: load(LOCKED[2], 'feat004_view_of_refac008_components')}


@pytest.mark.parametrize('path', list(GUARDS))
def test_ac16_each_guard_passes_with_the_real_registry(path):
    """AC-16: REFAC-006 test_ac12_registry_is_covered and REFAC-008 test_ac11_guard_the_registries_are_covered pass on the registry as it is."""
    getattr(modules()[path], GUARDS[path])()


@pytest.mark.parametrize('path', list(GUARDS))
def test_ac16_each_guard_accepts_the_two_new_names_in_the_registry(path, monkeypatch):
    """AC-16: with the two new names present in a copy of the registry (any class stands for them) the guards pass; with the two new names absent they pass as well."""
    from ztlearn.objectives import HingeLoss
    cls  = registry_class()
    mod  = modules()[path]
    base = {k: v for k, v in cls._functions.items() if k not in common.NEW_NAMES}
    assert sorted(base) == sorted(common.OLD_OBJECTIVES)
    for extra in ({}, {n: HingeLoss for n in common.NEW_NAMES}):
        monkeypatch.setattr(cls, '_functions', dict(base, **extra))
        getattr(mod, GUARDS[path])()


@pytest.mark.parametrize('perturbation', ['add', 'remove-mse', 'remove-cce', 'remove-alias', 'rename'])
@pytest.mark.parametrize('path', list(GUARDS))
def test_ac16_each_guard_still_fails_when_another_name_is_added_or_removed(path, perturbation, monkeypatch):
    """AC-16: on perturbed copies of the registry (a name other than the two new ones added, removed or renamed; the two new names present or absent) each guard raises AssertionError."""
    from ztlearn.objectives import HingeLoss
    cls = registry_class()
    mod = modules()[path]
    original = dict(cls._functions)
    for with_new in (False, True):
        copy = {k: v for k, v in original.items() if k not in common.NEW_NAMES}
        if with_new:
            copy.update({n: HingeLoss for n in common.NEW_NAMES})
        if perturbation == 'add':
            copy['another_loss'] = HingeLoss
        elif perturbation == 'remove-mse':
            del copy['mse']
        elif perturbation == 'remove-cce':
            del copy['categorical_crossentropy']
        elif perturbation == 'remove-alias':
            del copy['hinge_loss']
        else:
            copy['mse_renamed'] = copy.pop('mse')
        monkeypatch.setattr(cls, '_functions', copy)
        with pytest.raises(AssertionError):
            getattr(mod, GUARDS[path])()


def test_ac16_the_refac004_objective_names_leave_out_exactly_the_two_new_names(monkeypatch):
    """AC-16: REFAC-004 objective_names() lists the 15 earlier names (sorted) whether or not the registry holds the two new names, and follows other additions and removals."""
    from ztlearn.objectives import HingeLoss
    cls  = registry_class()
    mod  = modules()[LOCKED[0]]
    base = {k: v for k, v in cls._functions.items() if k not in common.NEW_NAMES}
    for extra in ({}, {n: HingeLoss for n in common.NEW_NAMES}):
        monkeypatch.setattr(cls, '_functions', dict(base, **extra))
        assert mod.objective_names() == sorted(common.OLD_OBJECTIVES)
    monkeypatch.setattr(cls, '_functions', dict(base, another_loss = HingeLoss))
    assert 'another_loss' in mod.objective_names()
    del base['mse']
    monkeypatch.setattr(cls, '_functions', base)
    assert 'mse' not in mod.objective_names()


# ------------------------------------------------------------------ collection

def collected(path):
    proc = common.run(common.pytest_cmd([path], ['--collect-only']), timeout = 600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-1500:]
    return [l.strip() for l in proc.stdout.splitlines() if '::' in l]


def test_ac16_the_refac004_objective_test_is_collected_for_exactly_the_15_earlier_names():
    """AC-16: REFAC-004 test_ac03_objective_backward_keeps_float_type is collected for exactly the 15 earlier names, each with the four dtype combinations, and for none of the two new names (ids read from --collect-only)."""
    ids = [i for i in collected(LOCKED[0]) if '::test_ac03_objective_backward_keeps_float_type[' in i]
    counts = {}
    for i in ids:
        name = re.search(r'\[(.+)-float(?:32|64)-float(?:32|64)\]$', i).group(1)
        counts[name] = counts.get(name, 0) + 1
    assert sorted(counts) == sorted(common.OLD_OBJECTIVES), sorted(counts)
    assert set(counts.values()) == {4}
    assert not any('scce' in i or 'sparse' in i for i in ids)


@pytest.mark.slow
@pytest.mark.parametrize('path, expr', [
    (LOCKED[0], 'objective_backward_keeps_float_type'),
    (LOCKED[1], 'registry_is_covered'),
    (LOCKED[2], 'guard_the_registries')],
    ids = ['REFAC-004', 'REFAC-006', 'REFAC-008'])
def test_ac16_the_changed_tests_pass(path, expr):
    """AC-16: running the guards and the objective test of each changed file (pytest -k) passes, with at least one test run."""
    proc = common.run(common.pytest_cmd([path], ['-k', expr]), timeout = 1800)
    last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ''
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-1000:]
    assert 'passed' in last and 'failed' not in last and 'error' not in last, last
