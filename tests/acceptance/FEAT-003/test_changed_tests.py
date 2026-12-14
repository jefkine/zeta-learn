# -*- coding: utf-8 -*-
"""FEAT-003 AC-13: the four changed locked tests of section 7.

The four guards are loaded from their own files with importlib (the real modules, not copies) and called as they are. The ids that
pytest collects from the files are read from a `--collect-only` run in a child process. No-existing-line-removed-or-altered is checked
against the per-line sha256 digests of the files at 97c1770 (locked_files_97c1770.json, made by gen_stored.py)."""

import difflib
import hashlib
import importlib.util
import json
import os
import re
import sys

import pytest

import f3common as common

ROOT = common.ROOT

LOCKED = ['tests/acceptance/REFAC-004/test_float_type.py',
          'tests/acceptance/REFAC-006/a6common.py',
          'tests/acceptance/REFAC-006/test_components.py',
          'tests/acceptance/REFAC-008/test_components.py']

# the only text that may be added to a line that already existed (the three names appended to a list or set of names)
ADDED_TEXT = re.compile(r",\s*'(?:gelu|silu|swish)'")


def stored():
    with open(os.path.join(common.HERE, 'locked_files_97c1770.json')) as f:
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


def diff_problems(old_digests, new_text):
    """ problems of the change from the old per-line digests to new_text: a deleted line, or an altered line that is not the old line plus
    the appended names. Inserted lines are always fine. """
    new_lines = new_text.split('\n')
    new_digests = [sha(l) for l in new_lines]
    problems = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old_digests, new_digests, autojunk = False).get_opcodes():
        if tag in ('equal', 'insert'):
            continue
        if tag == 'replace':
            # every old line of the block must reappear, in order, once the appended names are taken away (other lines of the block are insertions)
            pointer = i1
            for j in range(j1, j2):
                if pointer < i2 and sha(ADDED_TEXT.sub('', new_lines[j])) == old_digests[pointer]:
                    pointer += 1
            if pointer == i2:
                continue
        problems.append((tag, i1 + 1, i2, [new_lines[j] for j in range(j1, min(j2, j1 + 3))]))
    return problems


def read(path):
    with open(os.path.join(ROOT, path), encoding = 'utf-8') as f:
        return f.read()


# ------------------------------------------------------------------ the checker itself

OLD_SAMPLE = ['a = 1', "names = ['x', 'y']", 'def f():', '    return 2', '']


def test_ac13_the_diff_checker_accepts_insertions_and_appended_names_and_rejects_the_rest():
    """AC-13 (control of the checker): added lines and appended 'gelu' / 'silu' / 'swish' pass; a deleted line, an altered line, a replaced line and other appended text fail."""
    old = [sha(l) for l in OLD_SAMPLE]
    ok  = ['a = 1', 'b = 3', "names = ['x', 'y', 'gelu', 'silu', 'swish']", 'def f():', '    return 2', '    # more', '', 'tail = 1']
    assert diff_problems(old, '\n'.join(ok)) == []
    bad = {'deleted' : ['a = 1', 'def f():', '    return 2', ''],
           'altered' : ['a = 2', "names = ['x', 'y']", 'def f():', '    return 2', ''],
           'replaced': ['a = 1', "names = ['x', 'z']", 'def f():', '    return 2', ''],
           'other-name': ['a = 1', "names = ['x', 'y', 'relu']", 'def f():', '    return 2', ''],
           'body'    : ['a = 1', "names = ['x', 'y']", 'def f():', '    return 3', '']}
    for label, lines in bad.items():
        assert diff_problems(old, '\n'.join(lines)), label


def test_ac13_the_stored_digests_are_those_of_97c1770():
    """AC-13 (data): the stored file has the four paths, each with a whole-file sha256 and one digest per line."""
    data = stored()
    assert sorted(data) == sorted(LOCKED)
    for path, rec in data.items():
        assert len(rec['sha256']) == 64 and len(rec['lines']) > 20, path


@pytest.mark.parametrize('path', LOCKED)
def test_ac13_no_existing_line_was_removed_or_altered(path):
    """AC-13: against the per-line digests of 97c1770, the current file only has added lines (plus the three names appended to the existing lists of names in REFAC-006 test_components.py); no line was removed or altered."""
    assert diff_problems(stored()[path]['lines'], read(path)) == []


def test_ac13_each_file_has_additions_and_the_additions_are_what_section_7_names():
    """AC-13: each of the four files has changed from 97c1770, and the added text names the new classes or names of section 7."""
    data = stored()
    text ={p: read(p) for p in LOCKED}
    assert all(sha(text[p]) != data[p]['sha256'] for p in LOCKED), [p for p in LOCKED if sha(text[p]) == data[p]['sha256']]
    assert "'LayerNormalization'" in text[LOCKED[0]] and "'RMSNorm'" in text[LOCKED[0]]
    assert 'LayerNormalization' in text[LOCKED[1]] and 'RMSNorm' in text[LOCKED[1]]
    for p in LOCKED[2:]:
        for name in common.NEW_ACTS:
            assert "'{}'".format(name) in text[p], (p, name)


# ------------------------------------------------------------------ the guards

def test_ac13_refac004_guard_passes():
    """AC-13: REFAC-004 test_ac05_every_exported_layer_class_has_a_case passes (a float32 case for LayerNormalization and for RMSNorm)."""
    mod = load(LOCKED[0], 'feat003_view_of_refac004_float_type')
    mod.test_ac05_every_exported_layer_class_has_a_case()
    covered = set()
    for factory, _, _ in mod.layer_cases().values():
        covered |= {type(l).__name__ for l in factory()}
    assert {'LayerNormalization', 'RMSNorm'} <= covered


def test_ac13_refac006_guards_pass():
    """AC-13: REFAC-006 test_ac11_registry_is_covered and test_ac13_layer_set_has_a_configuration_for_every_layer pass."""
    mod = load(LOCKED[2], 'feat003_view_of_refac006_components')
    mod.test_ac11_registry_is_covered()
    mod.test_ac13_layer_set_has_a_configuration_for_every_layer()
    assert {'LayerNormalization', 'RMSNorm'} <= set(mod.layer_set())


def test_ac13_refac006_configurations_build_and_have_the_expected_shape():
    """AC-13: the two new REFAC-006 layer configurations build the layers they name."""
    mod = load(LOCKED[1], 'feat003_view_of_refac006_a6common')
    cases = mod.layer_cases()
    for name in ('LayerNormalization', 'RMSNorm'):
        factory, shape, batch, scale, ints = cases[name]
        assert type(factory()).__name__ == name and ints is False and batch >= 1


def test_ac13_refac008_guard_passes():
    """AC-13: REFAC-008 test_ac11_guard_the_registries_are_covered passes."""
    mod = load(LOCKED[3], 'feat003_view_of_refac008_components')
    mod.test_ac11_guard_the_registries_are_covered()
    assert set(common.NEW_ACTS) <= set(mod.ACT_NAMES)


# ------------------------------------------------------------------ collection

def collected(path):
    proc = common.run(common.pytest_cmd([path], ['--collect-only']), timeout = 600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-1500:]
    return [l.strip() for l in proc.stdout.splitlines() if '::' in l]


@pytest.mark.parametrize('path, tests', [
    (LOCKED[2], ['test_ac11_activation_tape_matches_backward_and_finite_differences']),
    (LOCKED[3], ['test_ac11_activation_forward_and_backward_equal_numpy',
                 'test_ac12_activation_manual_gradient_matches_finite_differences_and_autograd'])],
    ids = ['REFAC-006', 'REFAC-008'])
def test_ac13_the_activation_tests_are_collected_for_the_three_new_names(path, tests):
    """AC-13: the REFAC-006 and REFAC-008 activation tests are collected for gelu, silu and swish (ids read from --collect-only)."""
    ids = collected(path)
    for test in tests:
        for name in common.NEW_ACTS:
            assert any(i.endswith('::{}[{}]'.format(test, name)) for i in ids), (test, name)
        for name in common.OLD_ACTS:
            assert any(i.endswith('::{}[{}]'.format(test, name)) for i in ids), (test, name)


def test_ac13_the_refac004_float_cases_are_collected_for_the_new_layers_and_activations():
    """AC-13: REFAC-004 test_float_type.py collects test_ac05_layers_keep_float32_under_float32 for LayerNormalization and RMSNorm and test_ac03_activation_keeps_float_type for gelu, silu, swish."""
    ids = collected(LOCKED[0])
    for case in ('LayerNormalization', 'RMSNorm'):
        assert any('::test_ac05_layers_keep_float32_under_float32[{}]'.format(case) in i for i in ids), case
    for name in common.NEW_ACTS:
        assert any('::test_ac03_activation_keeps_float_type[{}-'.format(name) in i for i in ids), name


# ------------------------------------------------------------------ the new cases pass (they run the real tests)

@pytest.mark.slow
@pytest.mark.parametrize('path, expr', [
    (LOCKED[0], 'every_exported_layer_class or LayerNormalization or RMSNorm or gelu or silu or swish'),
    (LOCKED[2], 'registry_is_covered or configuration_for_every_layer or gelu or silu or swish'),
    (LOCKED[3], 'guard_the_registries or gelu or silu or swish')],
    ids = ['REFAC-004', 'REFAC-006', 'REFAC-008'])
def test_ac13_the_new_and_guard_cases_of_each_changed_file_pass(path, expr):
    """AC-13: running the guards and the cases that name the new layers / activations in each changed file (pytest -k) passes, with at least one test run."""
    proc = common.run(common.pytest_cmd([path], ['-k', expr]), timeout = 1800)
    last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ''
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-1000:]
    assert 'passed' in last and 'failed' not in last and 'error' not in last, last
