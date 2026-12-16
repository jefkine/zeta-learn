# -*- coding: utf-8 -*-
"""FEAT-009 AC-12: the four changed locked tests of section 7, against the per-line sha256 digests of the files at commit 5acfb2a
(locked_files_5acfb2a.json, made by gen_stored.py from `git show`).

Guard files (REFAC-004 test_float_type.py, REFAC-006 a6common.py): changed by inserted lines only, and among the inserted lines are the quoted case name 'MixtureOfExperts' and a line naming FEAT-009.
No cap on the number of inserted lines is written here, and lines inserted by later tasks are tolerated. The guards are loaded from their own files with importlib (the real modules, not copies).
FEAT-006 test_structure.py: every line outside test_ac01_constructor_signatures_and_defaults is unchanged, the set of top-level function names is
unchanged, and inside that test only the docstring and the expected list of TransformerBlock changed.
FEAT-006 test_changed_tests.py: every line outside test_ac15_every_inserted_line_names_feat_006_or_one_of_the_four_classes is unchanged, the set of top-level
function names is unchanged, and that test no longer has the `stray` check but still asserts that FEAT-006 and the four class names are among the inserted lines."""

import ast
import difflib
import hashlib
import importlib.util
import json
import os
import re
import sys

import numpy as np
import pytest

import f9common as common

ROOT = common.ROOT

GUARDS    = ['tests/acceptance/REFAC-004/test_float_type.py', 'tests/acceptance/REFAC-006/a6common.py']
STRUCTURE = 'tests/acceptance/FEAT-006/test_structure.py'
NAMED     = 'test_ac01_constructor_signatures_and_defaults'
CHANGED   = 'tests/acceptance/FEAT-006/test_changed_tests.py'
CHANGED_TEST = 'test_ac15_every_inserted_line_names_feat_006_or_one_of_the_four_classes'


def stored():
    with open(os.path.join(common.HERE, 'locked_files_5acfb2a.json')) as f:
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


def names_moe(line):
    return re.search(r'(?<![A-Za-z0-9_])MixtureOfExperts(?![A-Za-z0-9_])', line) is not None


OLD_SAMPLE = ['a = 1', 'def f():', '    return 2', '']


def test_ac12_the_diff_checker_accepts_insertions_and_rejects_the_rest():
    """AC-12 (control of the checker): added lines pass; a deleted line, an altered line, a replaced line and a trailing-comma change fail."""
    old = [sha(l) for l in OLD_SAMPLE]
    assert diff(old, '\n'.join(['a = 1', '# new', 'def f():', '    return 9', '    return 2', '']))[0] == []
    for label, lines in {'deleted': ['a = 1', 'def f():', ''], 'altered': ['a = 1', 'def f():', '    return 3', ''],
                         'replaced': ['b = 1', 'def f():', '    return 2', ''],
                         'trailing-comma': ['a = 1,', 'def f():', '    return 2', '']}.items():
        assert diff(old, '\n'.join(lines))[0], label


def test_ac12_the_stored_digests_are_those_of_5acfb2a():
    """AC-12 (data): the stored file has the four paths, each with a whole-file sha256 and one digest per line (more than 50 lines each), and the range of the named test in test_structure.py, which is one of its top-level functions."""
    data = stored()
    assert sorted(data) == sorted(GUARDS + [STRUCTURE, CHANGED])
    for path, rec in data.items():
        assert len(rec['sha256']) == 64 and len(rec['lines']) > 50, path
    for path, name in ((STRUCTURE, NAMED), (CHANGED, CHANGED_TEST)):
        rec = data[path]
        assert name in rec['functions'] and rec['test']['name'] == name and 0 < rec['test']['first_line'] < rec['test']['last_line'] < len(rec['lines']), path


# ------------------------------------------------------------------ the two guard files

@pytest.mark.parametrize('path', GUARDS)
def test_ac12_no_existing_line_was_removed_or_altered_in_a_guard_file(path):
    """AC-12: against the per-line digests of 5acfb2a the current guard file only has inserted lines (nothing removed, nothing altered)."""
    problems, _ = diff(stored()[path]['lines'], read(path))
    assert problems == []


@pytest.mark.parametrize('path', GUARDS)
def test_ac12_the_lines_inserted_since_5acfb2a_include_the_mixture_of_experts_case(path):
    """AC-12: the guard file differs from 5acfb2a (it gained lines), and among the lines inserted since then are the quoted case name 'MixtureOfExperts' and a line naming FEAT-009. Other inserted lines (of later tasks) are tolerated; no cap on the number of inserted lines."""
    text = read(path)
    assert sha(text) != stored()[path]['sha256'], 'the file is unchanged'
    _, added = diff(stored()[path]['lines'], text)
    assert added
    assert any("'MixtureOfExperts'" in l for l in added), added
    assert any(re.search(r'(?<![A-Za-z0-9_])FEAT-009(?![A-Za-z0-9_])', l) for l in added), added


@pytest.mark.parametrize('path', GUARDS)
def test_ac12_the_lines_inserted_for_mixture_of_experts_do_not_name_transformer_block_or_feat_006(path):
    """AC-12: the inserted lines that name MixtureOfExperts (and the FEAT-009 comment line) are worded plainly: none of them names TransformerBlock or FEAT-006 (the workaround for the old stray check of FEAT-006 must not come back). Lines of other tasks are not looked at."""
    _, added = diff(stored()[path]['lines'], read(path))
    mine = [l for l in added if names_moe(l) or 'FEAT-009' in l]
    assert mine
    for l in mine:
        assert 'TransformerBlock' not in l and 'FEAT-006' not in l, l


def test_ac12_the_guard_files_still_import_without_the_class():
    """AC-12 (design): both guard files are looked up lazily: REFAC-004's layer_cases() and REFAC-006's layer_cases() return their tables (with the key MixtureOfExperts) whether or not the class exists, because the class is only looked up when a case is built."""
    mod4 = load(GUARDS[0], 'feat009_view_of_refac004_float_type')
    mod6 = load(GUARDS[1], 'feat009_view_of_refac006_a6common')
    assert 'MixtureOfExperts' in mod4.layer_cases() and 'MixtureOfExperts' in mod6.layer_cases()


def test_ac12_refac004_guard_passes_and_the_case_builds_the_class():
    """AC-12: REFAC-004 test_ac05_every_exported_layer_class_has_a_case passes, and the covered classes include MixtureOfExperts (the case builds the layer)."""
    mod = load(GUARDS[0], 'feat009_view_of_refac004_float_type_2')
    mod.test_ac05_every_exported_layer_class_has_a_case()
    covered = set()
    for factory, _, _ in mod.layer_cases().values():
        covered |= {type(l).__name__ for l in factory()}
    assert 'MixtureOfExperts' in covered


def test_ac12_refac006_guard_passes_and_the_configuration_builds_the_class():
    """AC-12: REFAC-006 test_ac13_layer_set_has_a_configuration_for_every_layer passes, and the layer set includes MixtureOfExperts."""
    mod = load('tests/acceptance/REFAC-006/test_components.py', 'feat009_view_of_refac006_components')
    mod.test_ac13_layer_set_has_a_configuration_for_every_layer()
    assert 'MixtureOfExperts' in set(mod.layer_set())


def test_ac12_the_refac006_configuration_builds_the_layer_it_names_and_the_layer_runs():
    """AC-12: the new REFAC-006 configuration builds MixtureOfExperts (found when the case is built), and the layer built as REFAC-006 builds it (build_layer, seeded values) gives a finite forward output of shape (batch, 3, 4) and finite gradients in manual mode."""
    mod = load(GUARDS[1], 'feat009_view_of_refac006_a6common')
    common.setup('numpy', 'manual', 'float64')
    factory, shape, batch, scale, ints = mod.layer_cases()['MixtureOfExperts']
    assert type(factory()).__name__ == 'MixtureOfExperts' and ints is False and batch >= 1 and tuple(shape) == (3, 4)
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


def test_ac12_the_refac004_float_case_is_collected():
    """AC-12: REFAC-004 test_float_type.py collects test_ac05_layers_keep_float32_under_float32 for MixtureOfExperts (ids read from --collect-only)."""
    ids = collected(GUARDS[0])
    assert any(i.endswith('::test_ac05_layers_keep_float32_under_float32[MixtureOfExperts]') for i in ids)


@pytest.mark.parametrize('path, expr', [
    (GUARDS[0], 'every_exported_layer_class or MixtureOfExperts'),
    ('tests/acceptance/REFAC-006/test_components.py', 'configuration_for_every_layer')],
    ids = ['REFAC-004', 'REFAC-006'])
def test_ac12_the_guards_and_the_new_case_pass_when_run_by_pytest(path, expr):
    """AC-12: running the guard and the case that names MixtureOfExperts (pytest -k) passes, with at least one test run and nothing failed, errored or skipped."""
    proc = common.run(common.pytest_cmd([path], ['-k', expr]), timeout = 1800)
    last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ''
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-1000:]
    assert 'passed' in last and 'failed' not in last and 'error' not in last and 'skipped' not in last, last
    if path == GUARDS[0]:
        assert int(re.search(r'(\d+) passed', last).group(1)) >= 2, last


# ------------------------------------------------------------------ FEAT-006 test_structure.py

def test_ac12_the_structure_file_changed_only_inside_the_named_test():
    """AC-12: against the per-line digests of 5acfb2a every changed, inserted or deleted line of FEAT-006 test_structure.py lies inside test_ac01_constructor_signatures_and_defaults (its line range at 5acfb2a); every line outside it is unchanged."""
    rec = stored()[STRUCTURE]
    first, last = rec['test']['first_line'], rec['test']['last_line']          # 1-based, inclusive
    text = read(STRUCTURE)
    assert sha(text) != rec['sha256'], 'the file is unchanged'
    _, ops = opcodes(rec['lines'], text)
    changes = [op for op in ops if op[0] != 'equal']
    assert changes, 'no change'
    for tag, i1, i2, j1, j2 in changes:                                        # i1, i2: 0-based half-open range of the old lines
        assert first - 1 <= i1 and i2 <= last and (i1 < i2 or first <= i1 < last), (tag, i1 + 1, i2)


def test_ac12_the_structure_file_has_the_same_top_level_functions_and_the_named_test_changed_only_in_two_places():
    """AC-12: the set and order of the top-level function names of FEAT-006 test_structure.py is that of 5acfb2a; inside the named test at most two old lines were altered (its docstring and the expected list of TransformerBlock), the docstring now names feed_forward and FEAT-009, the expected list ends with ('feed_forward', None), and the two assertions of the test are still there."""
    rec = stored()[STRUCTURE]
    text = read(STRUCTURE)
    tree = ast.parse(text)
    assert [n.name for n in tree.body if isinstance(n, ast.FunctionDef)] == rec['functions']
    _, ops = opcodes(rec['lines'], text)
    altered = sum(i2 - i1 for tag, i1, i2, j1, j2 in ops if tag != 'equal')
    assert altered <= 2, altered
    node = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == NAMED][0]
    doc = ast.get_docstring(node) or ''
    assert 'feed_forward' in doc and 'FEAT-009' in doc
    body = ast.get_source_segment(text, node)
    assert re.search(r"\('normalization', 'layer'\),\s*\('feed_forward', None\)\]", body), 'the expected list of TransformerBlock does not end with (feed_forward, None)'
    assert 'assert got == want' in body and 'type(default) is want' in body


def test_ac12_the_changed_structure_test_passes_when_run_by_pytest():
    """AC-12: FEAT-006 test_structure.py -k constructor_signatures passes (the new argument exists with the default None, last) with exactly one test run and nothing failed, errored or skipped."""
    proc = common.run(common.pytest_cmd([STRUCTURE], ['-k', NAMED]), timeout = 1800)
    last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ''
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-1000:]
    assert '1 passed' in last and 'failed' not in last and 'error' not in last and 'skipped' not in last, last


# ------------------------------------------------------------------ FEAT-006 test_changed_tests.py

def test_ac12_the_changed_tests_file_changed_only_inside_the_named_test():
    """AC-12: against the per-line digests of 5acfb2a every changed, inserted or deleted line of FEAT-006 test_changed_tests.py lies inside test_ac15_every_inserted_line_names_feat_006_or_one_of_the_four_classes (its line range at 5acfb2a, decorator included); every line outside it is unchanged; the set and order of top-level function names is that of 5acfb2a."""
    rec = stored()[CHANGED]
    first, last = rec['test']['first_line'], rec['test']['last_line']
    text = read(CHANGED)
    assert sha(text) != rec['sha256'], 'the file is unchanged'
    _, ops = opcodes(rec['lines'], text)
    changes = [op for op in ops if op[0] != 'equal']
    assert changes, 'no change'
    for tag, i1, i2, j1, j2 in changes:
        assert first - 1 <= i1 and i2 <= last and (i1 < i2 or first <= i1 < last), (tag, i1 + 1, i2)
    assert [n.name for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)] == rec['functions']


def test_ac12_the_named_test_has_no_stray_check_but_still_asserts_the_four_classes():
    """AC-12: the named test of FEAT-006 test_changed_tests.py has no `stray` name any more, still reads the inserted lines, asserts that FEAT-006 is among them and loops over the four class names, and still has its parametrization over the two guard files."""
    text = read(CHANGED)
    node = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == CHANGED_TEST][0]
    body = ast.get_source_segment(text, node)
    assert 'stray' not in body
    assert not any(isinstance(n, ast.Name) and n.id == 'stray' for n in ast.walk(node))
    assert 'assert added' in body and "assert 'FEAT-006' in joined" in body
    assert 'for name in common.NEW_CLASSES' in body and "\"'{}'\".format(name) in joined" in body
    assert 'GUARDS' in ast.get_source_segment(text, node.decorator_list[0])
    doc = ast.get_docstring(node) or ''
    assert 'FEAT-009' in doc and 'later tasks' in doc


def test_ac12_the_changed_named_test_passes_when_run_by_pytest():
    """AC-12: FEAT-006 test_changed_tests.py -k every_inserted_line passes for both guard files (2 tests, nothing failed, errored or skipped)."""
    proc = common.run(common.pytest_cmd([CHANGED], ['-k', 'every_inserted_line']), timeout = 1800)
    last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ''
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-1000:]
    assert '2 passed' in last and 'failed' not in last and 'error' not in last and 'skipped' not in last, last
