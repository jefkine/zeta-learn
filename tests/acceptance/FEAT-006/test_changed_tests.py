# -*- coding: utf-8 -*-
"""FEAT-006 AC-15: the four changed locked tests of section 7.

Guard files (REFAC-004 test_float_type.py, REFAC-006 a6common.py): changed by inserted lines only (per-line sha256 digests at 69cd74e,
locked_files_69cd74e.json made by gen_stored.py), every inserted line names FEAT-006 or one of the four classes, no cap on the number of
inserted lines. The guards are loaded from their own files with importlib (the real modules, not copies) and called as they are.
Cap files (FEAT-004 and FEAT-005 test_changed_tests.py): each differs from 69cd74e in exactly one line, `MAX_ADDED_LINES = 6`, which is
now `MAX_ADDED_LINES = 100` with a trailing comment naming FEAT-006."""

import difflib
import hashlib
import importlib.util
import json
import os
import re
import sys

import numpy as np
import pytest

import f6common as common

ROOT = common.ROOT

GUARDS = ['tests/acceptance/REFAC-004/test_float_type.py',
          'tests/acceptance/REFAC-006/a6common.py']
CAPS   = ['tests/acceptance/FEAT-004/test_changed_tests.py',
          'tests/acceptance/FEAT-005/test_changed_tests.py']
OLD_CAP_LINE = 'MAX_ADDED_LINES = 6'
NEW_CAP_LINE = re.compile(r'^MAX_ADDED_LINES = 100\s*#.*FEAT-006')


def stored():
    with open(os.path.join(common.HERE, 'locked_files_69cd74e.json')) as f:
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


def opcodes(old_digests, new_text):
    new_lines   = new_text.split('\n')
    new_digests = [sha(l) for l in new_lines]
    return new_lines, difflib.SequenceMatcher(None, old_digests, new_digests, autojunk = False).get_opcodes()


def diff(old_digests, new_text):
    """ (problems, inserted lines): a problem is a deleted or altered line (anything but an equal run or an insertion) """
    new_lines, ops = opcodes(old_digests, new_text)
    problems, added = [], []
    for tag, i1, i2, j1, j2 in ops:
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


def test_ac15_the_stored_digests_are_those_of_69cd74e():
    """AC-15 (data): the stored file has the four paths, each with a whole-file sha256 and one digest per line, and the two cap files contain the line `MAX_ADDED_LINES = 6` once."""
    data = stored()
    assert sorted(data) == sorted(GUARDS + CAPS)
    for path, rec in data.items():
        assert len(rec['sha256']) == 64 and len(rec['lines']) > 50, path
    for path in CAPS:
        assert data[path]['lines'].count(sha(OLD_CAP_LINE)) == 1, path


# ------------------------------------------------------------------ the two guard files

@pytest.mark.parametrize('path', GUARDS)
def test_ac15_no_existing_line_was_removed_or_altered_in_a_guard_file(path):
    """AC-15: against the per-line digests of 69cd74e the current guard file only has inserted lines (nothing removed, nothing altered)."""
    problems, _ = diff(stored()[path]['lines'], read(path))
    assert problems == []


@pytest.mark.parametrize('path', GUARDS)
def test_ac15_every_inserted_line_names_feat_006_or_one_of_the_four_classes(path):
    """AC-15: the guard file differs from 69cd74e (it gained lines), every inserted line names FEAT-006 or one of FeedForward, TransformerBlock, PositionalEmbedding, PositionalEncoding, and together they name FEAT-006 and each class as a quoted case name. There is no cap on the number of inserted lines."""
    text = read(path)
    assert sha(text) != stored()[path]['sha256'], 'the file is unchanged'
    _, added = diff(stored()[path]['lines'], text)
    assert added
    stray = [l for l in added if 'FEAT-006' not in l and not any(re.search(r'(?<![A-Za-z0-9_])' + c + r'(?![A-Za-z0-9_])', l) for c in common.NEW_CLASSES)]
    assert stray == [], stray
    joined = '\n'.join(added)
    assert 'FEAT-006' in joined
    for name in common.NEW_CLASSES:
        assert "'{}'".format(name) in joined, name


def test_ac15_refac004_guard_passes():
    """AC-15: REFAC-004 test_ac05_every_exported_layer_class_has_a_case passes, and the covered classes include the four new ones."""
    mod = load(GUARDS[0], 'feat006_view_of_refac004_float_type')
    mod.test_ac05_every_exported_layer_class_has_a_case()
    covered = set()
    for factory, _, _ in mod.layer_cases().values():
        covered |= {type(l).__name__ for l in factory()}
    assert set(common.NEW_CLASSES) <= covered


def test_ac15_refac006_guard_passes():
    """AC-15: REFAC-006 test_ac13_layer_set_has_a_configuration_for_every_layer passes, and the layer set includes the four new classes."""
    mod = load('tests/acceptance/REFAC-006/test_components.py', 'feat006_view_of_refac006_components')
    mod.test_ac13_layer_set_has_a_configuration_for_every_layer()
    assert set(common.NEW_CLASSES) <= set(mod.layer_set())


def test_ac15_the_refac006_configurations_build_the_layers_they_name_and_the_layers_run():
    """AC-15: the four new REFAC-006 configurations build the classes they name (found when the case is built), and the layer built as REFAC-006 builds it (build_layer, seeded values) gives a finite forward output of shape (batch, 3, 4) and finite gradients in manual mode."""
    mod = load(GUARDS[1], 'feat006_view_of_refac006_a6common')
    cases = mod.layer_cases()
    common.setup('numpy', 'manual', 'float64')
    for name in common.NEW_CLASSES:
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


def test_ac15_the_refac004_float_cases_are_collected_for_the_four_layers():
    """AC-15: REFAC-004 test_float_type.py collects test_ac05_layers_keep_float32_under_float32 for each of the four new classes (ids read from --collect-only)."""
    ids = collected(GUARDS[0])
    for case in common.NEW_CLASSES:
        assert any(i.endswith('::test_ac05_layers_keep_float32_under_float32[{}]'.format(case)) for i in ids), case


@pytest.mark.parametrize('path, expr', [
    (GUARDS[0], 'every_exported_layer_class or FeedForward or TransformerBlock or PositionalEmbedding or PositionalEncoding'),
    ('tests/acceptance/REFAC-006/test_components.py', 'configuration_for_every_layer')],
    ids = ['REFAC-004', 'REFAC-006'])
def test_ac15_the_guards_and_new_cases_pass_when_run_by_pytest(path, expr):
    """AC-15: running the guard and the cases that name the new layers in each changed file (pytest -k) passes, with at least one test run and nothing failed, errored or skipped."""
    proc = common.run(common.pytest_cmd([path], ['-k', expr]), timeout = 1800)
    last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ''
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-1000:]
    assert 'passed' in last and 'failed' not in last and 'error' not in last and 'skipped' not in last, last
    if 'REFAC-004' in path or path == GUARDS[0]:
        assert int(re.search(r'(\d+) passed', last).group(1)) >= 5, last


# ------------------------------------------------------------------ the two cap files

@pytest.mark.parametrize('path', CAPS)
def test_ac15_a_cap_file_differs_from_69cd74e_in_the_one_line_of_section_7_and_nowhere_else(path):
    """AC-15: the file differs from 69cd74e in exactly one line: `MAX_ADDED_LINES = 6` is replaced by `MAX_ADDED_LINES = 100` with a trailing comment naming FEAT-006; nothing inserted, deleted or altered elsewhere."""
    text = read(path)
    assert sha(text) != stored()[path]['sha256'], 'the file is unchanged'
    new_lines, ops = opcodes(stored()[path]['lines'], text)
    changes = [op for op in ops if op[0] != 'equal']
    assert len(changes) == 1, changes
    tag, i1, i2, j1, j2 = changes[0]
    assert tag == 'replace' and i2 - i1 == 1 and j2 - j1 == 1, changes
    assert stored()[path]['lines'][i1] == sha(OLD_CAP_LINE)
    assert NEW_CAP_LINE.match(new_lines[j1]), new_lines[j1]


@pytest.mark.parametrize('path', CAPS)
def test_ac15_the_cap_files_still_check_that_no_line_was_removed_or_altered(path):
    """AC-15 / section 7: the check that no existing line was removed or altered stays in each cap file (its tests still compare against the stored per-line digests with the same difflib opcodes)."""
    text = read(path)
    assert 'locked_files_' in text and "tag == 'insert'" in text and 'problems' in text


def test_ac15_the_cap_files_tests_pass_when_run_by_pytest():
    """AC-15: the tests of FEAT-004 and FEAT-005 test_changed_tests.py (not the slow ones) pass in separate pytest processes, with at least one test run and nothing failed, errored or skipped: their guards see the four new classes and the new line counts."""
    for path in CAPS:
        proc = common.run(common.pytest_cmd([path], ['-m', 'not slow']), timeout = 3000)
        last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ''
        assert proc.returncode == 0, path + '\n' + proc.stdout[-3000:] + proc.stderr[-1000:]
        assert 'passed' in last and 'failed' not in last and 'error' not in last and 'skipped' not in last, last
