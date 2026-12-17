# -*- coding: utf-8 -*-
"""FEAT-011 AC-14: the four changed locked tests of section 7, against the per-line sha256 digests of the files at commit c42e7ff
(locked_files_c42e7ff.json, made by gen_stored.py from `git show`).

Guard files (REFAC-004 test_float_type.py, REFAC-006 a6common.py): changed by inserted lines only, and among the inserted lines are the quoted
case name 'TiedDense' and a line naming FEAT-011. No cap on the number of inserted lines is written here, and lines inserted by later tasks are
tolerated. The guards are loaded from their own files with importlib (the real modules, not copies).
FEAT-007 test_structure.py: every line outside test_ac01_the_constructor_signature_and_defaults_are_those_of_section_4 is unchanged, the set of
top-level function names is unchanged, inside that test no expected name or default was removed and only the first 15 names and their defaults
are compared (checked on stand-in classes with more and with fewer or changed arguments), and the docstring says that later arguments are
tolerated.
FEAT-010 test_changed_tests.py: every line outside test_ac11_the_named_test_names_the_two_arguments_and_feat_010_and_keeps_its_checks is
unchanged, the set of top-level function names is unchanged, and inside that test exactly one line changed: the text it looks for in the FEAT-007
test (`assert names == [`) is `assert names[:15] == [`; the line is otherwise the old line."""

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

import f11common as common

ROOT = common.ROOT

FLOAT_CASES   = 'tests/acceptance/REFAC-004/test_float_type.py'
GUARD_CASES   = 'tests/acceptance/REFAC-006/a6common.py'
GUARDS        = [FLOAT_CASES, GUARD_CASES]
STRUCTURE     = 'tests/acceptance/FEAT-007/test_structure.py'
NAMED_STRUCT  = 'test_ac01_the_constructor_signature_and_defaults_are_those_of_section_4'
CHANGED       = 'tests/acceptance/FEAT-010/test_changed_tests.py'
NAMED_CHANGED = 'test_ac11_the_named_test_names_the_two_arguments_and_feat_010_and_keeps_its_checks'
OLD_TEXT, NEW_TEXT = "assert names == [", "assert names[:15] == ["


def stored():
    with open(os.path.join(common.HERE, 'locked_files_c42e7ff.json')) as f:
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


def outside(old_digests, new_text, first, last):
    """ the changes that are not inside the old lines first..last (1-based, inclusive); an insertion at the edge of the range does not count """
    _, ops = opcodes(old_digests, new_text)
    bad = []
    for tag, i1, i2, j1, j2 in ops:
        if tag == 'equal':
            continue
        inside = first - 1 <= i1 and i2 <= last and (i1 < i2 or first <= i1 < last)
        if not inside:
            bad.append((tag, i1 + 1, i2))
    return bad


def functions(text):
    return [n.name for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)]


def named_node(text, name):
    found = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(found) == 1, name
    return found[0]


OLD_SAMPLE = ['a = 1', 'def f():', '    return 2', '']


def test_ac14_the_diff_checkers_accept_what_they_should_and_reject_the_rest():
    """AC-14 (control of the checkers): inserted lines pass the insertion-only check; a deleted, an altered, a replaced line and a trailing
    comma fail it. The range check passes changes inside the range and fails an altered line before or after it, a deleted line outside it
    and an inserted line outside it."""
    old = [sha(l) for l in OLD_SAMPLE]
    assert diff(old, '\n'.join(['a = 1', '# new', 'def f():', '    return 9', '    return 2', '']))[0] == []
    for label, lines in {'deleted': ['a = 1', 'def f():', ''], 'altered': ['a = 1', 'def f():', '    return 3', ''],
                         'replaced': ['b = 1', 'def f():', '    return 2', ''], 'trailing-comma': ['a = 1,', 'def f():', '    return 2', '']}.items():
        assert diff(old, '\n'.join(lines))[0], label
    sample = ['import x', '', 'def keep():', '    return 1', '', 'def named():', '    a = 1', '    return a', '', 'def other():', '    return 3', '']
    dig = [sha(l) for l in sample]
    assert outside(dig, '\n'.join(sample[:6] + ['    a = 2', '    b = 3'] + sample[7:]), 6, 8) == []
    for label, lines in {'before': ['import y'] + sample[1:], 'after': sample[:-2] + ['    return 4', ''], 'deleted': sample[:3] + sample[4:],
                         'inserted-outside': sample[:10] + ['    y = 1'] + sample[10:]}.items():
        assert outside(dig, '\n'.join(lines), 6, 8), label


def test_ac14_the_stored_digests_are_those_of_c42e7ff():
    """AC-14 (data): the stored file has the four paths, each with a whole-file sha256, one digest per line (more than 50 lines each) and the
    names of the top-level functions; the two named tests are among their file's functions and their line ranges are inside the file."""
    data = stored()
    assert sorted(data) == sorted(GUARDS + [STRUCTURE, CHANGED])
    for path, rec in data.items():
        assert len(rec['sha256']) == 64 and len(rec['lines']) > 50 and rec['functions'], path
    for path, name in ((STRUCTURE, NAMED_STRUCT), (CHANGED, NAMED_CHANGED)):
        rec = data[path]
        assert name in rec['functions'] and rec['test']['name'] == name and 0 < rec['test']['first_line'] < rec['test']['last_line'] < len(rec['lines']), path


# ------------------------------------------------------------------ the two guard files

@pytest.mark.parametrize('path', GUARDS)
def test_ac14_no_existing_line_was_removed_or_altered_in_a_guard_file(path):
    """AC-14: against the per-line digests of c42e7ff the current guard file only has inserted lines (nothing removed, nothing altered), and
    the set and order of its top-level functions is unchanged."""
    problems, _ = diff(stored()[path]['lines'], read(path))
    assert problems == []
    assert functions(read(path)) == stored()[path]['functions']


@pytest.mark.parametrize('path', GUARDS)
def test_ac14_the_lines_inserted_since_c42e7ff_include_the_tied_dense_case(path):
    """AC-14: the guard file differs from c42e7ff (it gained lines), and among the lines inserted since then are the quoted case name
    'TiedDense' and a line naming FEAT-011. Other inserted lines (of later tasks) are tolerated; no cap on the number of inserted lines."""
    text = read(path)
    assert sha(text) != stored()[path]['sha256'], 'the file is unchanged'
    _, added = diff(stored()[path]['lines'], text)
    assert added
    assert any("'TiedDense'" in l for l in added), added
    assert any(re.search(r'(?<![A-Za-z0-9_])FEAT-011(?![A-Za-z0-9_])', l) for l in added), added


@pytest.mark.parametrize('path', GUARDS)
def test_ac14_the_inserted_lines_that_name_the_new_class_or_task_do_not_name_other_tasks(path):
    """AC-14: the inserted lines that name TiedDense or FEAT-011 are worded plainly: none of them names another task (FEAT-0nn other than
    FEAT-011). Lines of other tasks are not looked at, and no inserted line is required to name this task."""
    _, added = diff(stored()[path]['lines'], read(path))
    mine = [l for l in added if 'TiedDense' in l or 'FEAT-011' in l]
    assert mine
    for l in mine:
        assert not [t for t in re.findall(r'(?:FEAT|REFAC)-\d+', l) if t != 'FEAT-011'], l


def test_ac14_the_guard_files_still_import_without_the_class():
    """AC-14 (design): both guard files are looked up lazily: REFAC-004's layer_cases() and REFAC-006's layer_cases() return their tables (with
    the key TiedDense) whether or not the class exists, because the class is only looked up when a case is built."""
    mod4 = load(FLOAT_CASES, 'feat011_view_of_refac004_float_type')
    mod6 = load(GUARD_CASES, 'feat011_view_of_refac006_a6common')
    assert 'TiedDense' in mod4.layer_cases() and 'TiedDense' in mod6.layer_cases()


def test_ac14_refac004_guard_passes_and_the_case_builds_the_class_after_its_source():
    """AC-14: REFAC-004 test_ac05_every_exported_layer_class_has_a_case passes, the covered classes include TiedDense, and the case is an
    Embedding followed by a TiedDense that uses it (the layers the case builds: [Embedding, TiedDense], the second one's source is the first)."""
    mod = load(FLOAT_CASES, 'feat011_view_of_refac004_float_type_2')
    mod.test_ac05_every_exported_layer_class_has_a_case()
    covered = set()
    for factory, _, _ in mod.layer_cases().values():
        covered |= {type(l).__name__ for l in factory()}
    assert 'TiedDense' in covered
    factory, x, forward_only = mod.layer_cases()['TiedDense']
    built = factory()
    assert [type(l).__name__ for l in built] == ['Embedding', 'TiedDense'] and built[1].source is built[0] and forward_only is False
    assert x.dtype == np.float32 and x.ndim == 2


def test_ac14_refac006_guard_passes_and_the_configuration_builds_the_class():
    """AC-14: REFAC-006 test_ac13_layer_set_has_a_configuration_for_every_layer passes, and the layer set includes TiedDense (the class has
    its own backward)."""
    mod = load('tests/acceptance/REFAC-006/test_components.py', 'feat011_view_of_refac006_components')
    mod.test_ac13_layer_set_has_a_configuration_for_every_layer()
    assert 'TiedDense' in set(mod.layer_set())


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac14_the_refac006_configuration_builds_the_layer_it_names_and_the_layer_runs(backend_name):
    """AC-14: the new REFAC-006 configuration builds TiedDense on a built Embedding (found when the case is built), and the layer built as
    REFAC-006 builds it (build_layer) gives a finite forward output of shape (batch, 3, 5) equal to x @ E^T (1e-12), a finite input gradient
    of the input's shape equal to G @ E, and no parameter."""
    mod = load(GUARD_CASES, 'feat011_view_of_refac006_a6common')
    common.setup(backend_name, 'manual', 'float64')
    factory, shape, batch, scale, ints = mod.layer_cases()['TiedDense']
    layer = factory()
    assert type(layer).__name__ == 'TiedDense' and ints is False and batch >= 1 and tuple(shape) == (3, 4)
    layer = mod.build_layer(layer, shape)
    assert layer.parameters() == [] and tuple(layer.output_shape) == (3, 5)
    x = mod.layer_inputs(shape, batch, scale, ints)
    E = common.to_np(layer.source.weights.value)
    assert E.shape == (5, 4)
    out = common.to_np(layer.forward(common.arr(x), True))
    assert out.shape == (batch, 3, 5) and np.all(np.isfinite(out))
    common.assert_close(out, x @ E.T, 1e-12, 'forward')
    g  = np.ones_like(out)
    dx = common.to_np(layer.backward(common.arr(g)))
    assert dx.shape == x.shape and np.all(np.isfinite(dx))
    common.assert_close(dx, g @ E, 1e-12, 'input gradient')


def collected(path):
    proc = common.run(common.pytest_cmd([path], ['--collect-only']), timeout = 600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-1500:]
    return [l.strip() for l in proc.stdout.splitlines() if '::' in l]


def test_ac14_the_refac004_float_case_is_collected():
    """AC-14: REFAC-004 test_float_type.py collects test_ac05_layers_keep_float32_under_float32 for TiedDense (ids read from --collect-only)."""
    ids = collected(FLOAT_CASES)
    assert any(i.endswith('::test_ac05_layers_keep_float32_under_float32[TiedDense]') for i in ids)


@pytest.mark.parametrize('path, expr', [
    (FLOAT_CASES, 'every_exported_layer_class or TiedDense'),
    ('tests/acceptance/REFAC-006/test_components.py', 'configuration_for_every_layer')],
    ids = ['REFAC-004', 'REFAC-006'])
def test_ac14_the_guards_and_the_new_case_pass_when_run_by_pytest(path, expr):
    """AC-14: running the guard and the case that names TiedDense (pytest -k) passes, with at least one test run and nothing failed, errored
    or skipped."""
    proc = common.run(common.pytest_cmd([path], ['-k', expr]), timeout = 1800)
    last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ''
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-1000:]
    assert 'passed' in last and 'failed' not in last and 'error' not in last and 'skipped' not in last, last


# ------------------------------------------------------------------ FEAT-007 test_structure.py

def test_ac14_the_feat_007_file_changed_only_inside_the_named_test_and_keeps_its_functions():
    """AC-14: against the per-line digests of c42e7ff the FEAT-007 test_structure.py differs from it (the change exists), every changed,
    inserted or deleted line lies inside test_ac01_the_constructor_signature_and_defaults_are_those_of_section_4 (its line range at c42e7ff),
    and the top-level function names, in order, are those of c42e7ff."""
    rec  = stored()[STRUCTURE]
    text = read(STRUCTURE)
    assert sha(text) != rec['sha256'], 'the file is unchanged'
    assert outside(rec['lines'], text, rec['test']['first_line'], rec['test']['last_line']) == []
    assert functions(text) == rec['functions']


def test_ac14_the_feat_007_test_compares_the_first_15_names_and_defaults_and_removes_none():
    """AC-14 / section 7: the named test compares names[:15] with the list of the 15 names in their order (vocab_size .. layer_prefix,
    num_experts, expert_top_k) and the defaults of names[5:15] with the dictionary of the ten defaults of c42e7ff (units None, activation
    'gelu', dropout 0.0, normalization 'layer', positional 'learned', init_method 'glorot_uniform', model_name 'ztlearn_gpt', layer_prefix '',
    num_experts None, expert_top_k None); it no longer compares the whole list; its docstring says that later arguments are tolerated; the
    check of the first five arguments' missing defaults and the float default of dropout remain."""
    text = read(STRUCTURE)
    node = named_node(text, NAMED_STRUCT)
    body = ast.get_source_segment(text, node)
    doc  = ast.get_docstring(node) or ''
    assert 'tolerated' in doc and 'first 15' in doc and 'num_experts' in doc and 'expert_top_k' in doc
    assert 'assert names[:15] == [' in body and 'assert names == [' not in body
    listed = re.search(r"assert names\[:15\] == \[(.*?)\]\n", body, re.S)
    assert listed is not None
    assert re.findall(r"'(\w+)'", listed.group(1)) == common.GPT_ARGS_15
    assert 'names[5:15]' in body and 'names[5:]' not in body
    defaults = re.search(r"assert defaults == (\{.*?\})\n", body, re.S)
    assert defaults is not None
    assert ast.literal_eval(defaults.group(1)) == {'units': None, 'activation': 'gelu', 'dropout': 0.0, 'normalization': 'layer',
                                                   'positional': 'learned', 'init_method': 'glorot_uniform', 'model_name': 'ztlearn_gpt',
                                                   'layer_prefix': '', 'num_experts': None, 'expert_top_k': None}
    assert 'inspect.Parameter.empty' in body and "isinstance(defaults['dropout'], float)" in body and 'names[:5]' in body


def stand_in(extra = '', **changes):
    """ a class whose signature is the 15 arguments of GPT (with the given changes of defaults) followed by `extra` text of arguments """
    defaults = dict(units = None, activation = "'gelu'", dropout = 0.0, normalization = "'layer'", positional = "'learned'",
                    init_method = "'glorot_uniform'", model_name = "'ztlearn_gpt'", layer_prefix = "''", num_experts = None, expert_top_k = None)
    defaults.update(changes)
    source = ('class Stand:\n    def __init__(self, vocab_size, max_length, embedding_dim, num_layers, num_heads, units = {units}, '
              'activation = {activation}, dropout = {dropout}, normalization = {normalization}, positional = {positional}, '
              'init_method = {init_method}, model_name = {model_name}, layer_prefix = {layer_prefix}, num_experts = {num_experts}, '
              'expert_top_k = {expert_top_k}{extra}):\n        pass\n').format(extra = extra, **defaults)
    scope = {}
    exec(source, scope)
    return scope['Stand']


def run_named_with(monkeypatch, cls):
    mod = load(STRUCTURE, 'feat011_view_of_feat007_structure')
    monkeypatch.setattr(mod.common, 'gpt_class', lambda: cls)
    getattr(mod, NAMED_STRUCT)()


def test_ac14_the_feat_007_test_tolerates_later_arguments(monkeypatch):
    """AC-14 / section 7: on a stand-in class with the 15 arguments and defaults of c42e7ff the named test passes, and it still passes when one
    argument (tie_weights = False) or two more arguments follow expert_top_k."""
    run_named_with(monkeypatch, stand_in())
    run_named_with(monkeypatch, stand_in(', tie_weights = False'))
    run_named_with(monkeypatch, stand_in(', tie_weights = False, rope = None'))


@pytest.mark.parametrize('label, kwargs', [
    ('changed-default-dropout', dict(dropout = 0.1)), ('changed-default-activation', dict(activation = "'relu'")),
    ('changed-default-num-experts', dict(num_experts = 2)), ('changed-default-layer-prefix', dict(layer_prefix = "'x'")),
    ('changed-default-expert-top-k', dict(expert_top_k = 1))])
def test_ac14_the_feat_007_test_still_rejects_a_changed_default(monkeypatch, label, kwargs):
    """AC-14 / section 7 (strength): the named test fails on a stand-in class whose default of one of the ten arguments differs from the
    default of c42e7ff (no expected default was removed)."""
    with pytest.raises(AssertionError):
        run_named_with(monkeypatch, stand_in(**kwargs))


def test_ac14_the_feat_007_test_still_rejects_a_missing_or_renamed_or_reordered_argument(monkeypatch):
    """AC-14 / section 7 (strength): the named test fails on a stand-in class without expert_top_k (14 arguments), with a different name for
    the 15th, and with the new argument put before expert_top_k."""
    source  = ('class Stand:\n    def __init__(self, vocab_size, max_length, embedding_dim, num_layers, num_heads, units = None, '
               "activation = 'gelu', dropout = 0.0, normalization = 'layer', positional = 'learned', init_method = 'glorot_uniform', "
               "model_name = 'ztlearn_gpt', layer_prefix = '', num_experts = None):\n        pass\n")
    scope = {}
    exec(source, scope)
    with pytest.raises(AssertionError):
        run_named_with(monkeypatch, scope['Stand'])
    renamed = {}
    exec(source.replace('num_experts = None)', 'num_experts = None, expert_k = None)'), renamed)
    with pytest.raises(AssertionError):
        run_named_with(monkeypatch, renamed['Stand'])
    reordered = {}
    exec(source.replace('num_experts = None)', 'tie_weights = False, num_experts = None, expert_top_k = None)'), reordered)
    with pytest.raises(AssertionError):
        run_named_with(monkeypatch, reordered['Stand'])


def test_ac14_the_feat_007_named_test_passes_when_run_by_pytest():
    """AC-14: FEAT-007 test_structure.py -k the named test passes in its own pytest process against the real GPT (which now has a 16th
    argument): exactly one test run, nothing failed, errored or skipped."""
    proc = common.run(common.pytest_cmd([STRUCTURE], ['-k', NAMED_STRUCT]), timeout = 1800)
    last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ''
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-1000:]
    assert '1 passed' in last and 'failed' not in last and 'error' not in last and 'skipped' not in last, last


# ------------------------------------------------------------------ FEAT-010 test_changed_tests.py

def test_ac14_the_feat_010_file_changed_in_exactly_one_line_inside_the_named_test():
    """AC-14 / section 7: against the per-line digests of c42e7ff the FEAT-010 test_changed_tests.py has exactly one changed line, a
    replacement of one line by one line; the line lies inside the named test (its range at c42e7ff); it is the old line with the text
    `assert names == [` changed to `assert names[:15] == [` and nothing else (the digest of the new line with that text put back is the
    stored digest of the old line); the top-level function names are unchanged."""
    rec  = stored()[CHANGED]
    text = read(CHANGED)
    assert sha(text) != rec['sha256'], 'the file is unchanged'
    new_lines, ops = opcodes(rec['lines'], text)
    changes = [op for op in ops if op[0] != 'equal']
    assert len(changes) == 1, changes
    tag, i1, i2, j1, j2 = changes[0]
    assert tag == 'replace' and i2 - i1 == 1 and j2 - j1 == 1, changes
    assert rec['test']['first_line'] <= i1 + 1 <= rec['test']['last_line']
    line = new_lines[j1]
    assert NEW_TEXT in line and OLD_TEXT not in line
    assert sha(line.replace(NEW_TEXT, OLD_TEXT)) == rec['lines'][i1]
    assert functions(text) == rec['functions']


def test_ac14_the_feat_010_named_test_keeps_its_other_assertions():
    """AC-14 / section 7: the named test of FEAT-010 still looks for the 15 names ending in 'num_experts', 'expert_top_k', for the defaults
    'num_experts': None, 'expert_top_k': None, for inspect.Parameter.empty and for the float default of dropout, and its docstring names
    num_experts, expert_top_k and FEAT-010."""
    text = read(CHANGED)
    node = named_node(text, NAMED_CHANGED)
    body = ast.get_source_segment(text, node)
    assert "assert 'assert names[:15] == [' in body" in body
    assert "'inspect.Parameter.empty' in body" in body and "isinstance(defaults['dropout'], float)" in body
    assert "re.search(r\"'layer_prefix',\\s*'num_experts',\\s*'expert_top_k'\\]\", body)" in body
    assert "re.search(r\"'num_experts': None,\\s*'expert_top_k': None\\}\", body)" in body
    doc = ast.get_docstring(node) or ''
    for word in ('num_experts', 'expert_top_k', 'FEAT-010'):
        assert word in doc, word


def test_ac14_the_feat_010_changed_tests_file_passes_when_run_by_pytest():
    """AC-14: tests/acceptance/FEAT-010/test_changed_tests.py passes as a whole in its own pytest process (the named test of FEAT-010 against
    the changed FEAT-007 test, the per-line digests of FEAT-007's file at f30bf15 and the run of the FEAT-007 test), nothing failed, errored
    or skipped."""
    proc = common.run(common.pytest_cmd([CHANGED]), timeout = 1800)
    last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ''
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-1000:]
    assert 'passed' in last and 'failed' not in last and 'error' not in last and 'skipped' not in last, last
