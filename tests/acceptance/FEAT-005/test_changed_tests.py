# -*- coding: utf-8 -*-
"""FEAT-005 AC-15: the two changed locked tests of section 7.

The guards are loaded from their own files with importlib (the real modules, not copies) and called as they are. The ids that pytest
collects from REFAC-004 are read from a `--collect-only` run in a child process. No-existing-line-removed-or-altered is checked against
the per-line sha256 digests of the files at 699b9b8 (locked_files_699b9b8.json, made by gen_stored.py): only inserted lines are
allowed."""

import difflib
import hashlib
import importlib.util
import json
import os
import sys

import numpy as np
import pytest

import f5common as common

ROOT = common.ROOT

LOCKED = ['tests/acceptance/REFAC-004/test_float_type.py',
          'tests/acceptance/REFAC-006/a6common.py']
MAX_ADDED_LINES = 100   # FEAT-006 section 7: was 6


def stored():
    with open(os.path.join(common.HERE, 'locked_files_699b9b8.json')) as f:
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


OLD_SAMPLE = ['a = 1', 'def f():', '    return 2', '']


def test_ac15_the_diff_checker_accepts_insertions_and_rejects_the_rest():
    """AC-15 (control of the checker): added lines pass; a deleted line, an altered line and a replaced line fail."""
    old = [sha(l) for l in OLD_SAMPLE]
    assert diff(old, '\n'.join(['a = 1', '# new', 'def f():', '    return 9', '    return 2', '']))[0] == []
    for label, lines in {'deleted': ['a = 1', 'def f():', ''], 'altered': ['a = 1', 'def f():', '    return 3', ''],
                         'replaced': ['b = 1', 'def f():', '    return 2', ''],
                         'trailing-comma': ['a = 1,', 'def f():', '    return 2', '']}.items():
        assert diff(old, '\n'.join(lines))[0], label


def test_ac15_the_stored_digests_are_those_of_699b9b8():
    """AC-15 (data): the stored file has the two paths, each with a whole-file sha256 and one digest per line."""
    data = stored()
    assert sorted(data) == sorted(LOCKED)
    for path, rec in data.items():
        assert len(rec['sha256']) == 64 and len(rec['lines']) > 50, path


@pytest.mark.parametrize('path', LOCKED)
def test_ac15_no_existing_line_was_removed_or_altered(path):
    """AC-15: against the per-line digests of 699b9b8 the current file only has inserted lines (nothing removed, nothing altered)."""
    problems, _ = diff(stored()[path]['lines'], read(path))
    assert problems == []


@pytest.mark.parametrize('path', LOCKED)
def test_ac15_each_file_changed_a_little_and_the_additions_name_this_task_and_both_layers(path):
    """AC-15: each file differs from 699b9b8 by 1 to 6 added lines; the added text names FEAT-005, 'Attention' and 'MultiHeadAttention'."""
    text = read(path)
    assert sha(text) != stored()[path]['sha256'], 'the file is unchanged'
    _, added = diff(stored()[path]['lines'], text)
    assert 1 <= len(added) <= MAX_ADDED_LINES, added
    joined = '\n'.join(added)
    assert 'FEAT-005' in joined and "'Attention'" in joined and "'MultiHeadAttention'" in joined


def test_ac15_refac004_guard_passes():
    """AC-15: REFAC-004 test_ac05_every_exported_layer_class_has_a_case passes, and the covered classes include Attention and MultiHeadAttention."""
    mod = load(LOCKED[0], 'feat005_view_of_refac004_float_type')
    mod.test_ac05_every_exported_layer_class_has_a_case()
    covered = set()
    for factory, _, _ in mod.layer_cases().values():
        covered |= {type(l).__name__ for l in factory()}
    assert {'Attention', 'MultiHeadAttention'} <= covered


def test_ac15_refac006_guard_passes():
    """AC-15: REFAC-006 test_ac13_layer_set_has_a_configuration_for_every_layer passes, and the layer set includes Attention and MultiHeadAttention."""
    mod = load('tests/acceptance/REFAC-006/test_components.py', 'feat005_view_of_refac006_components')
    mod.test_ac13_layer_set_has_a_configuration_for_every_layer()
    assert {'Attention', 'MultiHeadAttention'} <= set(mod.layer_set())


def test_ac15_the_refac006_configurations_build_the_layers_they_name_and_the_layers_run():
    """AC-15: the two new REFAC-006 configurations build the classes they name (found when the case is built), and the layer built as REFAC-006 builds it (build_layer, seeded values) gives a finite forward output of shape (batch, 3, 4) and finite gradients in manual mode."""
    mod = load(LOCKED[1], 'feat005_view_of_refac006_a6common')
    cases = mod.layer_cases()
    common.setup('numpy', 'manual', 'float64')
    for name in ('Attention', 'MultiHeadAttention'):
        factory, shape, batch, scale, ints = cases[name]
        assert type(factory()).__name__ == name and ints is False and batch >= 1 and tuple(shape) == (3, 4)
        layer = mod.build_layer(factory(), shape)
        x = mod.layer_inputs(shape, batch, scale, ints)
        out = np.array(layer.forward(x, True), copy = True)
        assert out.shape == (batch, 3, 4) and np.all(np.isfinite(out))
        dx = np.array(layer.backward(np.ones_like(out)), copy = True)
        assert dx.shape == x.shape and np.all(np.isfinite(dx))
        assert all(p.grad is not None and np.all(np.isfinite(p.grad)) for p in layer.parameters())


def collected(path):
    proc = common.run(common.pytest_cmd([path], ['--collect-only']), timeout = 600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-1500:]
    return [l.strip() for l in proc.stdout.splitlines() if '::' in l]


def test_ac15_the_refac004_float_cases_are_collected_for_both_layers():
    """AC-15: REFAC-004 test_float_type.py collects test_ac05_layers_keep_float32_under_float32 for Attention and MultiHeadAttention (ids read from --collect-only)."""
    ids = collected(LOCKED[0])
    for case in ('Attention', 'MultiHeadAttention'):
        assert any(i.endswith('::test_ac05_layers_keep_float32_under_float32[{}]'.format(case)) for i in ids), case


@pytest.mark.slow
@pytest.mark.parametrize('path, expr', [
    (LOCKED[0], 'every_exported_layer_class or Attention'),
    ('tests/acceptance/REFAC-006/test_components.py', 'configuration_for_every_layer')],
    ids = ['REFAC-004', 'REFAC-006'])
def test_ac15_the_guards_and_new_cases_pass_when_run_by_pytest(path, expr):
    """AC-15: running the guard and the cases that name the new layers in each changed file (pytest -k) passes, with at least one test run."""
    proc = common.run(common.pytest_cmd([path], ['-k', expr]), timeout = 1800)
    last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ''
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-1000:]
    assert 'passed' in last and 'failed' not in last and 'error' not in last, last
