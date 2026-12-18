# -*- coding: utf-8 -*-
"""FEAT-014 AC-11: the two changed locked tests of section 7, tests/acceptance/REFAC-004/test_float_type.py and
tests/acceptance/REFAC-006/a6common.py, against the per-line sha256 digests of the files at commit 6b848b0 (locked_files_6b848b0.json, made by
gen_stored.py from `git show`).

Checked: each file differs from 6b848b0 by inserted lines only (nothing removed, nothing altered), the set and order of its top-level function names
is unchanged, the quoted case names 'CrossAttention' and 'DecoderBlock' are among the inserted lines, the guards of both files hold with the two
classes exported (REFAC-004 test_ac05_every_exported_layer_class_has_a_case, REFAC-006 test_ac13_layer_set_has_a_configuration_for_every_layer), the
two cases of each file build a layer that holds the class they name and run (REFAC-004: float32 through Sequential; REFAC-006: the machinery of
REFAC-006 itself, the tape against the hand-written backward and against finite differences), the tables are made without the classes being looked
up, and the quick sets of both suites (not slow) pass in their own pytest processes. No cap on the number of inserted lines is written here, no
inserted line is required to name this task, and lines inserted by later tasks are tolerated."""

import ast
import difflib
import hashlib
import importlib.util
import json
import os
import sys
import types

import numpy as np
import pytest

import f14common as common

ROOT   = common.ROOT
FLOAT  = 'tests/acceptance/REFAC-004/test_float_type.py'
CASES  = 'tests/acceptance/REFAC-006/a6common.py'
GUARDS = [FLOAT, CASES]
NAMES  = ['CrossAttention', 'DecoderBlock']
DOCS   = 'tests/acceptance/FEAT-012/test_static_docs.py'
NAMED  = 'test_ac12_the_layer_packages_export_the_names_of_ae180a0'


def stored():
    with open(os.path.join(common.HERE, 'locked_files_6b848b0.json')) as f:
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
    """ (problems, inserted lines): a problem is a deleted or altered line (anything but an equal run or an insertion) """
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


def functions(text):
    return [n.name for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)]


def test_ac11_the_diff_checker_accepts_insertions_and_rejects_the_rest():
    """AC-11 (control of the checker): inserted lines pass; a deleted, an altered, a replaced line and a trailing comma fail."""
    old = [sha(l) for l in ['a = 1', 'def f():', '    return 2', '']]
    assert diff(old, '\n'.join(['a = 1', '# new', 'def f():', '    return 9', '    return 2', '']))[0] == []
    for label, lines in {'deleted': ['a = 1', 'def f():', ''], 'altered': ['a = 1', 'def f():', '    return 3', ''],
                         'replaced': ['b = 1', 'def f():', '    return 2', ''], 'trailing-comma': ['a = 1,', 'def f():', '    return 2', '']}.items():
        assert diff(old, '\n'.join(lines))[0], label


def test_ac11_the_stored_digests_are_those_of_6b848b0():
    """AC-11 (data): the stored file has the three paths (the two guard files and the FEAT-012 file), each with a whole-file sha256, one digest per line (more than 100 lines each) and the
    names of the top-level functions."""
    data = stored()
    assert sorted(data) == sorted(GUARDS + [DOCS])
    for path, rec in data.items():
        assert len(rec['sha256']) == 64 and len(rec['lines']) > 100 and rec['functions'], path


@pytest.mark.parametrize('path', GUARDS)
def test_ac11_no_existing_line_was_removed_or_altered_and_the_functions_are_unchanged(path):
    """AC-11: against the per-line digests of 6b848b0 the current file only has inserted lines (nothing removed, nothing altered), and the
    set and order of its top-level functions (the test functions of REFAC-004, the helpers of REFAC-006) is unchanged."""
    text = read(path)
    problems, _ = diff(stored()[path]['lines'], text)
    assert problems == []
    assert functions(text) == stored()[path]['functions']


@pytest.mark.parametrize('path', GUARDS)
def test_ac11_the_file_gained_the_two_case_names(path):
    """AC-11: the guard file differs from 6b848b0 (it gained lines), and among the inserted lines are the quoted case names 'CrossAttention'
    and 'DecoderBlock'. Other inserted lines (also of later tasks) are tolerated; no cap on their number."""
    text = read(path)
    assert sha(text) != stored()[path]['sha256'], 'the file is unchanged'
    _, added = diff(stored()[path]['lines'], text)
    assert added
    for name in NAMES:
        assert any("'{}'".format(name) in l for l in added), name


def test_ac11_the_guard_files_are_made_without_looking_the_classes_up():
    """AC-11 (design): both layer_cases() tables, with the key CrossAttention and DecoderBlock, are made when the two classes are missing from
    ztlearn.dl.layers (they are looked up when a case is built, as for the earlier rows)."""
    from ztlearn.dl import layers
    mod4 = load(FLOAT, 'feat014_view_of_refac004_float_type_lazy')
    mod6 = load(CASES, 'feat014_view_of_refac006_a6common_lazy')
    saved = {n: layers.__dict__.pop(n) for n in NAMES if n in layers.__dict__}
    try:
        for name in NAMES:
            assert name not in layers.__dict__
        assert set(NAMES) <= set(mod4.layer_cases()) and set(NAMES) <= set(mod6.layer_cases())
    finally:
        layers.__dict__.update(saved)


# ------------------------------------------------------------------ REFAC-004

def test_ac11_refac004_guard_passes_with_the_two_classes_exported():
    """AC-11: REFAC-004 test_ac05_every_exported_layer_class_has_a_case passes with CrossAttention and DecoderBlock exported from
    ztlearn.dl.layers (the guard is not weakened: a class that is exported and has no case still makes it fail, see the next test)."""
    from ztlearn.dl import layers
    assert all(hasattr(layers, n) for n in NAMES), 'the classes are not exported'
    mod = load(FLOAT, 'feat014_view_of_refac004_float_type')
    mod.test_ac05_every_exported_layer_class_has_a_case()
    assert set(NAMES) <= set(mod.exported_layer_classes())


def test_ac11_refac004_guard_still_fails_for_an_exported_class_without_a_case(monkeypatch):
    """AC-11 (strength): with one more exported layer class that no case covers, the REFAC-004 guard fails (AssertionError)."""
    from ztlearn.dl import layers
    mod = load(FLOAT, 'feat014_view_of_refac004_float_type_2')

    class Uncovered(layers.Layer):
        def forward(self, inputs, training = False):
            return inputs

    monkeypatch.setattr(layers, 'Uncovered', Uncovered, raising = False)
    with pytest.raises(AssertionError):
        mod.test_ac05_every_exported_layer_class_has_a_case()


@pytest.mark.parametrize('name', NAMES)
def test_ac11_refac004_case_builds_a_model_that_holds_the_class_and_runs_in_float32(name):
    """AC-11: the REFAC-004 case of each class builds layers that go through Sequential (add), hold a layer of the class named (a descendant in
    all_layers()), have float32 parameters, and give float32 output, input gradient and parameter gradients (the float32 test of REFAC-004
    itself is collected for the case, see the next test)."""
    from ztlearn.dl import layers
    from ztlearn.dl.models import Sequential
    mod = load(FLOAT, 'feat014_view_of_refac004_float_type_3')
    factory, x, forward_only = mod.layer_cases()[name]
    assert forward_only is False and x.dtype == np.float32
    common.setup('numpy', 'manual', 'float32')
    model = Sequential(init_method = 'he_uniform')
    for layer in factory():
        model.add(layer)
    assert any(isinstance(l, getattr(layers, name)) for l in model.all_layers())
    out = x
    for layer in model.layers:
        out = layer.forward(out, True)
        assert out.dtype == np.float32
    grad = np.ones(out.shape, dtype = np.float32)
    for layer in reversed(model.layers):
        grad = layer.backward(grad)
        assert np.asarray(grad).dtype == np.float32
    assert model.parameters() and all(p.value.dtype == np.float32 and p.grad is not None and p.grad.dtype == np.float32 for p in model.parameters())


def collected(path):
    proc = common.run(common.pytest_cmd([path], ['--collect-only']), timeout = 600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-1500:]
    return [l.strip() for l in proc.stdout.splitlines() if '::' in l]


def test_ac11_the_refac004_float_cases_are_collected_for_the_two_classes():
    """AC-11: REFAC-004 test_float_type.py collects test_ac05_layers_keep_float32_under_float32 for CrossAttention and DecoderBlock (ids read
    from --collect-only)."""
    ids = collected(FLOAT)
    for name in NAMES:
        assert any(i.endswith('::test_ac05_layers_keep_float32_under_float32[{}]'.format(name)) for i in ids), name


# ------------------------------------------------------------------ REFAC-006

def test_ac11_refac006_guard_passes_and_the_layer_set_includes_the_two_classes():
    """AC-11: REFAC-006 test_ac13_layer_set_has_a_configuration_for_every_layer passes with the two classes exported, and the layer set (the
    exported classes with their own backward) includes both."""
    mod = load('tests/acceptance/REFAC-006/test_components.py', 'feat014_view_of_refac006_components')
    mod.test_ac13_layer_set_has_a_configuration_for_every_layer()
    assert set(NAMES) <= set(mod.layer_set())


@pytest.mark.parametrize('name', NAMES)
def test_ac11_the_refac006_configuration_builds_a_layer_that_holds_the_class_and_runs(name):
    """AC-11: the REFAC-006 configuration of each class gives a layer that, built as REFAC-006 builds it (build_layer, seeded values), holds a
    layer of the class named, has parameters, gives a finite output and a finite input gradient of the input's shape (a one-input layer: the
    case is shape preserving) and a finite gradient on every parameter in manual mode."""
    from ztlearn.dl import layers
    mod = load(CASES, 'feat014_view_of_refac006_a6common')
    common.setup('numpy', 'manual', 'float64')   # the helpers of REFAC-006 seed the parameters with numpy arrays
    factory, shape, batch, scale, ints = mod.layer_cases()[name]
    assert ints is False and batch >= 1
    layer = mod.build_layer(factory(), shape)
    assert any(isinstance(l, getattr(layers, name)) for l in layer.iter_layers())
    assert layer.parameters()
    x   = mod.layer_inputs(shape, batch, scale, ints)
    out = common.to_np(layer.forward(common.arr(x), True))
    assert out.shape == x.shape and np.all(np.isfinite(out))
    dx = common.to_np(layer.backward(common.arr(np.ones_like(out))))
    assert dx.shape == x.shape and np.all(np.isfinite(dx))
    assert all(p.grad is not None and np.all(np.isfinite(common.to_np(p.grad))) for p in layer.parameters())


@pytest.mark.parametrize('name', NAMES)
def test_ac11_the_refac006_configuration_passes_the_tape_and_finite_difference_check_of_refac006(name):
    """AC-11: the REFAC-006 machinery itself (check_layer of test_components.py: the tape forward equals the plain forward, the tape gradients of
    every parameter and of the input equal the hand-written backward within 1e-9 relative and 1e-12 absolute, and equal finite differences
    within 1e-5) accepts the configuration of each class, so the small layer the configuration defines has a right backward."""
    mod_components = load('tests/acceptance/REFAC-006/test_components.py', 'feat014_view_of_refac006_components_2')
    mod = mod_components.common
    common.setup('numpy', 'manual', 'float64')
    from ztlearn import backend as B
    B.set_floatx('float64')
    factory, shape, batch, scale, ints = mod.layer_cases()[name]
    mod.set_mode('manual')
    layer = mod.build_layer(factory(), shape)
    x     = mod.layer_inputs(shape, batch, scale, ints)
    mod_components.check_layer(layer, x, ints, 1e-5)


# ------------------------------------------------------------------ the quick sets of both suites

@pytest.mark.parametrize('suite', ['REFAC-004', 'REFAC-006'])
def test_ac11_the_quick_set_of_the_suite_passes(suite):
    """AC-11: `pytest tests/acceptance/<suite> -m "not slow"` passes in its own pytest process with at least one test run and nothing failed,
    errored, skipped or deselected beyond the slow ones: REFAC-004 and REFAC-006."""
    proc = common.run(common.pytest_cmd(['tests/acceptance/' + suite], ['-m', 'not slow']), timeout = 3000)
    last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ''
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-1000:]
    assert 'passed' in last and 'failed' not in last and 'error' not in last and 'skipped' not in last, last


# ------------------------------------------------------------------ the FEAT-012 test of section 7 (D6)

def outside(old_digests, new_text, first, last):
    """ the changes that are not inside the old lines first..last (1-based, inclusive); an insertion at the edge of the range does not count """
    new_digests = [sha(l) for l in new_text.split('\n')]
    bad = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old_digests, new_digests, autojunk = False).get_opcodes():
        if tag == 'equal':
            continue
        if not (first - 1 <= i1 and i2 <= last and (i1 < i2 or first <= i1 < last)):
            bad.append((tag, i1 + 1, i2))
    return bad


SAMPLE = ['import x', '', 'def keep():', '    return 1', '', 'def named():', '    a = 1', '    return a', '', 'def other():', '    return 3', '']


def test_ac11_the_range_checker_accepts_changes_inside_and_rejects_the_rest():
    """AC-11 (control of the checker): changes inside the range pass; an altered line before or after it, a deleted line outside it and an
    inserted line outside it fail."""
    dig = [sha(l) for l in SAMPLE]
    assert outside(dig, '\n'.join(SAMPLE[:6] + ['    a = 2', '    b = 3'] + SAMPLE[7:]), 6, 8) == []
    for label, lines in {'before': ['import y'] + SAMPLE[1:], 'after': SAMPLE[:-2] + ['    return 4', ''], 'deleted': SAMPLE[:3] + SAMPLE[4:],
                         'inserted-outside': SAMPLE[:10] + ['    y = 1'] + SAMPLE[10:]}.items():
        assert outside(dig, '\n'.join(lines), 6, 8), label


def test_ac11_the_stored_digests_of_the_feat012_file_name_the_test_and_its_range():
    """AC-11 (data): the stored record of the FEAT-012 file has a sha256, one digest per line, the function names including the named test, and
    the line range of the named test."""
    rec = stored()[DOCS]
    assert len(rec['sha256']) == 64 and 100 < len(rec['lines']) and NAMED in rec['functions']
    assert rec['test']['name'] == NAMED and 0 < rec['test']['first_line'] < rec['test']['last_line'] < len(rec['lines'])


def test_ac11_the_feat012_file_changed_only_inside_the_named_test_and_keeps_its_functions():
    """AC-11: against the per-line digests of 6b848b0 the FEAT-012 file differs from it, every changed, inserted or deleted line lies inside the
    named test (its range at 6b848b0), and the top-level function names, in order, are those of 6b848b0."""
    rec  = stored()[DOCS]
    text = read(DOCS)
    assert sha(text) != rec['sha256'], 'the file is unchanged'
    assert outside(rec['lines'], text, rec['test']['first_line'], rec['test']['last_line']) == []
    assert functions(text) == rec['functions']


def test_ac11_the_named_feat012_test_says_in_its_docstring_that_later_names_are_tolerated():
    """AC-11: the docstring of the named test mentions that names added by a later task are tolerated."""
    node = [n for n in ast.parse(read(DOCS)).body if isinstance(n, ast.FunctionDef) and n.name == NAMED][0]
    doc  = (ast.get_docstring(node) or '').lower()
    assert 'tolerated' in doc and 'later' in doc, doc


def run_named(stored_names, present):
    """ run the named test with the stored names replaced by stored_names ({module: names}) and the packages replaced by stand-ins holding
    `present` ({module: names}) """
    mod  = load(DOCS, 'feat012_static_docs_standin')
    fake = {m: types.SimpleNamespace(**{n: 1 for n in names}) for m, names in present.items()}
    mod.stored = lambda name: stored_names
    mod.importlib = types.SimpleNamespace(import_module = lambda m: fake[m])
    getattr(mod, NAMED)()


def test_ac11_the_named_feat012_test_tolerates_added_names_and_rejects_a_removed_name():
    """AC-11 (stand-in packages): the named test passes when the packages hold every stored name, also with extra names (a class and a module
    added later), and fails when one stored name is missing from one package."""
    want = {'pkg.a': ['A', 'B'], 'pkg.b': ['C']}
    run_named(want, want)
    run_named(want, {'pkg.a': ['A', 'B', 'CrossAttention', 'cross'], 'pkg.b': ['C', 'DecoderBlock', 'decoder']})
    with pytest.raises(AssertionError):
        run_named(want, {'pkg.a': ['A'], 'pkg.b': ['C', 'X']})
    with pytest.raises(AssertionError):
        run_named(want, {'pkg.a': ['A', 'B'], 'pkg.b': []})


def test_ac11_the_named_feat012_test_passes_in_its_own_pytest_process():
    """AC-11: pytest on the FEAT-012 file with -k and the named test, in its own process (PYTHONPATH the repository root), passes: one passed,
    nothing failed."""
    proc = common.run(common.pytest_cmd([DOCS], ['-k', NAMED]))
    last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ''
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-1000:]
    assert '1 passed' in last and 'failed' not in last and 'error' not in last, last
