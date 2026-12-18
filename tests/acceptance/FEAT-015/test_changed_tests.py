# -*- coding: utf-8 -*-
"""FEAT-015 AC-12: the two changed locked tests of section 7, tests/acceptance/REFAC-004/test_float_type.py and
tests/acceptance/REFAC-006/a6common.py, against the per-line sha256 digests of the files at commit 5182212 (locked_files_5182212.json, made by
gen_stored.py from `git show`).

Checked: each file differs from 5182212 by inserted lines only (nothing removed, nothing altered), the set and order of its top-level function names
is unchanged, the quoted case name 'EncoderDecoder' is among the inserted lines, the guards of both files hold with the class exported (REFAC-004
test_ac05_every_exported_layer_class_has_a_case, REFAC-006 test_ac13_layer_set_has_a_configuration_for_every_layer), the case of each file builds a
layer that holds the class it names and runs (REFAC-004: float32 through Sequential; REFAC-006: the machinery of REFAC-006 itself, the tape against
the hand-written backward and against finite differences, on integer inputs), the tables are made without the class being looked up, and the quick
sets of both suites (not slow) pass in their own pytest processes. No cap on the number of inserted lines is written here, no inserted line is
required to name this task, and lines inserted by later tasks are tolerated."""

import ast
import difflib
import hashlib
import importlib.util
import json
import os
import sys

import numpy as np
import pytest

import f15common as common

ROOT   = common.ROOT
FLOAT  = 'tests/acceptance/REFAC-004/test_float_type.py'
CASES  = 'tests/acceptance/REFAC-006/a6common.py'
GUARDS = [FLOAT, CASES]
PERP   = 'tests/acceptance/FEAT-008/test_perplexity.py'
PERP_TEST = 'test_ac01_the_only_name_added_to_utils_all_is_perplexity_and_none_is_removed'
NAME   = 'EncoderDecoder'


def stored():
    with open(os.path.join(common.HERE, 'locked_files_5182212.json')) as f:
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


def test_ac12_the_diff_checker_accepts_insertions_and_rejects_the_rest():
    """AC-12 (control of the checker): inserted lines pass; a deleted, an altered, a replaced line and a trailing comma fail."""
    old = [sha(l) for l in ['a = 1', 'def f():', '    return 2', '']]
    assert diff(old, '\n'.join(['a = 1', '# new', 'def f():', '    return 9', '    return 2', '']))[0] == []
    for label, lines in {'deleted': ['a = 1', 'def f():', ''], 'altered': ['a = 1', 'def f():', '    return 3', ''],
                         'replaced': ['b = 1', 'def f():', '    return 2', ''], 'trailing-comma': ['a = 1,', 'def f():', '    return 2', '']}.items():
        assert diff(old, '\n'.join(lines))[0], label


def test_ac12_the_stored_digests_are_those_of_5182212():
    """AC-12 (data): the stored file has the three paths (REFAC-004, REFAC-006 and the FEAT-008 file), each with a whole-file sha256, one digest per line (more than 100 lines each) and the
    names of the top-level functions."""
    data = stored()
    assert sorted(data) == sorted(GUARDS + [PERP])
    for path, rec in data.items():
        assert len(rec['sha256']) == 64 and len(rec['lines']) > 100 and rec['functions'], path


@pytest.mark.parametrize('path', GUARDS)
def test_ac12_no_existing_line_was_removed_or_altered_and_the_functions_are_unchanged(path):
    """AC-12: against the per-line digests of 5182212 the current file only has inserted lines (nothing removed, nothing altered), and the
    set and order of its top-level functions (the test functions of REFAC-004, the helpers of REFAC-006) is unchanged."""
    text = read(path)
    problems, _ = diff(stored()[path]['lines'], text)
    assert problems == []
    assert functions(text) == stored()[path]['functions']


@pytest.mark.parametrize('path', GUARDS)
def test_ac12_the_file_gained_the_case_name(path):
    """AC-12: the guard file differs from 5182212 (it gained lines), and among the inserted lines is the quoted case name 'EncoderDecoder'.
    Other inserted lines (also of later tasks) are tolerated; no cap on their number."""
    text = read(path)
    assert sha(text) != stored()[path]['sha256'], 'the file is unchanged'
    _, added = diff(stored()[path]['lines'], text)
    assert added and any("'{}'".format(NAME) in l for l in added)


def test_ac12_the_guard_files_are_made_without_looking_the_class_up():
    """AC-12 (design): both layer_cases() tables, with the key EncoderDecoder, are made when the class is missing from ztlearn.dl.layers (it is
    looked up when a case is built, as for the earlier rows)."""
    from ztlearn.dl import layers
    mod4 = load(FLOAT, 'feat015_view_of_refac004_float_type_lazy')
    mod6 = load(CASES, 'feat015_view_of_refac006_a6common_lazy')
    saved = {n: layers.__dict__.pop(n) for n in (NAME,) if n in layers.__dict__}
    try:
        assert NAME not in layers.__dict__
        assert NAME in mod4.layer_cases() and NAME in mod6.layer_cases()
    finally:
        layers.__dict__.update(saved)


# ------------------------------------------------------------------ REFAC-004

def test_ac12_refac004_guard_passes_with_the_class_exported():
    """AC-12: REFAC-004 test_ac05_every_exported_layer_class_has_a_case passes with EncoderDecoder exported from ztlearn.dl.layers (the guard is
    not weakened: a class that is exported and has no case still makes it fail, see the next test)."""
    from ztlearn.dl import layers
    assert hasattr(layers, NAME), 'the class is not exported'
    mod = load(FLOAT, 'feat015_view_of_refac004_float_type')
    mod.test_ac05_every_exported_layer_class_has_a_case()
    assert NAME in mod.exported_layer_classes()


def test_ac12_refac004_guard_still_fails_for_an_exported_class_without_a_case(monkeypatch):
    """AC-12 (strength): with one more exported layer class that no case covers, the REFAC-004 guard fails (AssertionError)."""
    from ztlearn.dl import layers
    mod = load(FLOAT, 'feat015_view_of_refac004_float_type_2')

    class Uncovered(layers.Layer):
        def forward(self, inputs, training = False):
            return inputs

    monkeypatch.setattr(layers, 'Uncovered', Uncovered, raising = False)
    with pytest.raises(AssertionError):
        mod.test_ac05_every_exported_layer_class_has_a_case()


def test_ac12_refac004_case_builds_a_model_that_holds_the_class_and_runs_in_float32():
    """AC-12: the REFAC-004 case builds layers that go through Sequential (add), hold an EncoderDecoder (a descendant in all_layers()), have
    float32 parameters, and give float32 output, input gradient and parameter gradients (the float32 test of REFAC-004 itself is collected for
    the case, see the next test). The input is an array of whole numbers in float32."""
    from ztlearn.dl import layers
    from ztlearn.dl.models import Sequential
    mod = load(FLOAT, 'feat015_view_of_refac004_float_type_3')
    factory, x, forward_only = mod.layer_cases()[NAME]
    assert forward_only is False and x.dtype == np.float32 and x.shape[1] == 6 and np.all(x == np.round(x))
    common.setup('numpy', 'manual', 'float32')
    model = Sequential(init_method = 'he_uniform')
    for layer in factory():
        model.add(layer)
    assert any(isinstance(l, getattr(layers, NAME)) for l in model.all_layers())
    out = x
    for layer in model.layers:
        out = layer.forward(out, True)
        assert out.dtype == np.float32
    grad = np.ones(out.shape, dtype = np.float32)
    for layer in reversed(model.layers):
        grad = layer.backward(grad)
        assert grad is None or np.asarray(grad).dtype == np.float32
    assert model.parameters() and all(p.value.dtype == np.float32 and p.grad is not None and p.grad.dtype == np.float32 for p in model.parameters())


def collected(path):
    proc = common.run(common.pytest_cmd([path], ['--collect-only']), timeout = 600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-1500:]
    return [l.strip() for l in proc.stdout.splitlines() if '::' in l]


def test_ac12_the_refac004_float_case_is_collected_for_the_class():
    """AC-12: REFAC-004 test_float_type.py collects test_ac05_layers_keep_float32_under_float32 for EncoderDecoder (ids read from --collect-only)."""
    ids = collected(FLOAT)
    assert any(i.endswith('::test_ac05_layers_keep_float32_under_float32[{}]'.format(NAME)) for i in ids)


# ------------------------------------------------------------------ REFAC-006

def test_ac12_refac006_guard_passes_and_the_layer_set_includes_the_class():
    """AC-12: REFAC-006 test_ac13_layer_set_has_a_configuration_for_every_layer passes with the class exported, and the layer set (the exported
    classes with their own backward) includes EncoderDecoder."""
    mod = load('tests/acceptance/REFAC-006/test_components.py', 'feat015_view_of_refac006_components')
    mod.test_ac13_layer_set_has_a_configuration_for_every_layer()
    assert NAME in mod.layer_set()


def test_ac12_the_refac006_configuration_builds_a_layer_that_holds_the_class_and_runs():
    """AC-12: the REFAC-006 configuration gives a layer that, built as REFAC-006 builds it (build_layer, seeded values), holds an
    EncoderDecoder, has parameters, takes integer inputs (the configuration says so), gives a finite output of shape (batch, 3, 4) and a
    finite input gradient of the input's shape and a finite gradient on every parameter in manual mode."""
    from ztlearn.dl import layers
    mod = load(CASES, 'feat015_view_of_refac006_a6common')
    common.setup('numpy', 'manual', 'float64')   # the helpers of REFAC-006 seed the parameters with numpy arrays
    factory, shape, batch, scale, ints = mod.layer_cases()[NAME]
    assert ints is True and batch >= 1 and tuple(shape) == (6,)
    layer = mod.build_layer(factory(), shape)
    assert any(isinstance(l, getattr(layers, NAME)) for l in layer.iter_layers())
    assert layer.parameters()
    x   = mod.layer_inputs(shape, batch, scale, ints)
    assert x.dtype.kind in 'iu' and x.shape == (batch, 6)
    out = common.to_np(layer.forward(x, True))
    assert out.shape == (batch, 3, 4) and np.all(np.isfinite(out))
    dx = common.to_np(layer.backward(common.arr(np.ones_like(out))))
    assert dx.shape == x.shape and np.all(np.isfinite(dx))
    assert all(p.grad is not None and np.all(np.isfinite(common.to_np(p.grad))) for p in layer.parameters())


def test_ac12_the_refac006_configuration_passes_the_tape_and_finite_difference_check_of_refac006():
    """AC-12: the REFAC-006 machinery itself (check_layer of test_components.py: the tape forward equals the plain forward, the tape gradients of
    every parameter equal the hand-written backward within 1e-9 relative and 1e-12 absolute, and equal finite differences within 1e-5; the
    input is integer, so the input gradient is not compared) accepts the configuration, so the small layer the configuration defines has a right
    backward."""
    mod_components = load('tests/acceptance/REFAC-006/test_components.py', 'feat015_view_of_refac006_components_2')
    mod = mod_components.common
    common.setup('numpy', 'manual', 'float64')
    from ztlearn import backend as B
    B.set_floatx('float64')
    factory, shape, batch, scale, ints = mod.layer_cases()[NAME]
    mod.set_mode('manual')
    layer = mod.build_layer(factory(), shape)
    x     = mod.layer_inputs(shape, batch, scale, ints)
    mod_components.check_layer(layer, x, ints, 1e-5)


# ------------------------------------------------------------------ the quick sets of both suites

@pytest.mark.parametrize('suite', ['REFAC-004', 'REFAC-006'])
def test_ac12_the_quick_set_of_the_suite_passes(suite):
    """AC-12: `pytest tests/acceptance/<suite> -m "not slow"` passes in its own pytest process with at least one test run and nothing failed,
    errored, skipped or deselected beyond the slow ones: REFAC-004 and REFAC-006."""
    proc = common.run(common.pytest_cmd(['tests/acceptance/' + suite], ['-m', 'not slow']), timeout = 3000)
    last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ''
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-1000:]
    assert 'passed' in last and 'failed' not in last and 'error' not in last and 'skipped' not in last, last


# ------------------------------------------------------------------ the FEAT-008 file (decision D7): only the named test differs

def span_of(text, name):
    node = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(node) == 1, name
    return node[0].lineno, node[0].end_lineno


def outside_changes(old_digests, new_text, name):
    """ opcodes (other than equal) whose new-line range is not inside the lines of the named test """
    first, last = span_of(new_text, name)
    new_digests = [sha(l) for l in new_text.split('\n')]
    bad = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old_digests, new_digests, autojunk = False).get_opcodes():
        if tag != 'equal' and not (first - 1 <= j1 and j2 <= last):
            bad.append((tag, i1 + 1, i2, j1 + 1, j2))
    return bad


def test_ac12_the_named_test_checker_accepts_changes_inside_and_rejects_outside():
    """AC-12 (control of the checker): a change inside the named function passes; a change in another function, or an inserted line between
    functions, is reported."""
    old  = 'def a():\n    return 1\n\n\ndef b():\n    return 2\n'
    olds = [sha(l) for l in old.split('\n')]
    assert outside_changes(olds, old.replace('return 2', 'return 3'), 'b') == []
    assert outside_changes(olds, old.replace('return 1', 'return 3'), 'b')
    assert outside_changes(olds, old.replace('\n\n\ndef b', '\n# x\n\n\ndef b'), 'b')


def test_ac12_the_feat008_file_differs_from_5182212_only_inside_the_named_test():
    """AC-12 / section 7 (D7): tests/acceptance/FEAT-008/test_perplexity.py differs from 5182212 (the named test changed) and only inside the
    named test, test_ac01_the_only_name_added_to_utils_all_is_perplexity_and_none_is_removed; the set and order of its top-level functions
    is unchanged (the function keeps its name)."""
    text = read(PERP)
    assert sha(text) != stored()[PERP]['sha256'], 'the file is unchanged'
    assert outside_changes(stored()[PERP]['lines'], text, PERP_TEST) == []
    assert functions(text) == stored()[PERP]['functions'] and PERP_TEST in functions(text)


def named_test_function():
    """ the named test, as it is in the file, run against a given __all__ (stand-in) """
    mod = load(PERP, 'feat015_view_of_feat008_test_perplexity')
    return getattr(mod, PERP_TEST)


def with_all(monkeypatch, names):
    import ztlearn.utils as utils
    monkeypatch.setattr(utils, '__all__', list(names))


def stored_before():
    with open(os.path.join(ROOT, 'tests', 'acceptance', 'FEAT-008', 'utils_all_88a3e4a.json')) as f:
        return json.load(f)


def test_ac12_the_named_feat008_test_tolerates_an_added_name_and_a_changed_order(monkeypatch):
    """AC-12 (stand-in): with __all__ = the 30 names of 88a3e4a, perplexity and one more name (also in another order) the named test passes."""
    before = stored_before()
    test   = named_test_function()
    with_all(monkeypatch, before + ['perplexity', 'seq2seq_pairs'])
    test()
    with_all(monkeypatch, ['seq2seq_pairs', 'perplexity'] + before[::-1])
    test()
    with_all(monkeypatch, before + ['perplexity'])
    test()


def test_ac12_the_named_feat008_test_rejects_a_removed_name_and_a_missing_perplexity(monkeypatch):
    """AC-12 (stand-in): with one name of 88a3e4a removed, or without perplexity, the named test fails (AssertionError)."""
    before = stored_before()
    test   = named_test_function()
    with_all(monkeypatch, before[1:] + ['perplexity', 'seq2seq_pairs'])
    with pytest.raises(AssertionError):
        test()
    with_all(monkeypatch, before + ['seq2seq_pairs'])
    with pytest.raises(AssertionError):
        test()


def test_ac12_the_named_feat008_test_passes_in_its_own_process():
    """AC-12: the named test passes in its own pytest process (PYTHONPATH is the repository root): exit 0, one test passed."""
    proc = common.run(common.pytest_cmd(['{}::{}'.format(PERP, PERP_TEST)]), timeout = 600)
    last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ''
    assert proc.returncode == 0 and '1 passed' in last and 'failed' not in last, proc.stdout[-2000:] + proc.stderr[-1000:]
