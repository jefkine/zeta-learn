# -*- coding: utf-8 -*-
"""FEAT-016 AC-14: the locked tests that only this task changes (the files that REFAC-011 also needs are checked by REFAC-011 AC-07). Each gets the smallest
change, shown to the human for approval at Gate A:

 * FEAT-014/test_unchanged.py: a LATER_CHANGES list (multihead.py, block.py) and a skip of those two paths in the byte-identical test (they keep a check that
   the file exists); the rest of the five files stay pinned.
 * FEAT-017/test_example_seq2seq.py: one replaced line, the option list of the example may also hold --min-digits.
 * REFAC-004/test_float_type.py, REFAC-006/test_components.py, REFAC-008/test_components.py: one inserted return line in objective_names() that leaves out
   the two names of the masked objective (as the line above it leaves out the two sparse names).
 * FEAT-015/test_interface.py: in the signature test, the default of compile's loss may be None as well as 'sparse_categorical_crossentropy' (one replaced line,
   its docstring extended by one line); the rest of the file, including the assertion that compile without a loss uses scce, is unchanged.
 * FEAT-004/conftest.py: an autouse fixture that removes the two names from the registry the FEAT-004 suite looks at (it specifies the registry of 30df9ec).
Checked against the per-line digests of the files at 6b19be5 (locked_files_6b19be5.json, made by gen_stored.py): only inserted comment / blank lines and the
lines named above differ, and the top-level function names that exist at 6b19be5 are still there; plus behaviour checks of the filters."""

import ast
import difflib
import hashlib
import importlib.util
import os
import sys

import pytest

import f16common as common

STORED = common.stored('locked_files_6b19be5.json')
F14  = 'tests/acceptance/FEAT-014/test_unchanged.py'
F4C  = 'tests/acceptance/FEAT-004/conftest.py'
R4   = 'tests/acceptance/REFAC-004/test_float_type.py'
R6   = 'tests/acceptance/REFAC-006/test_components.py'
R8   = 'tests/acceptance/REFAC-008/test_components.py'
F17E = 'tests/acceptance/FEAT-017/test_example_seq2seq.py'
F15I = 'tests/acceptance/FEAT-015/test_interface.py'
OBJ  = [R4, R6, R8]
NEW  = ('masked_sparse_categorical_crossentropy', 'masked_scce')
OLD_SPARSE = ('sparse_categorical_crossentropy', 'scce')
F14_CODE = [["LATER_CHANGES = ['ztlearn/dl/layers/attention/multihead.py', 'ztlearn/dl/layers/transformer/block.py']"],
            ['if path in LATER_CHANGES:', 'assert os.path.isfile(os.path.join(ROOT, path)), path', 'return']]
STORED_LINE_TEXT = "    assert [n for n, _ in c][:2] == ['loss', 'optimizer'] and c[0][1].default == 'sparse_categorical_crossentropy' and c[1][1].default == {}"
OBJ_CODE = ["return sorted(n for n in ObjectiveFunction._functions if n not in ('sparse_categorical_crossentropy', 'scce', 'masked_sparse_categorical_crossentropy', 'masked_scce'))"]


def sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def diff(path):
    old = STORED[path]['lines']
    new = common.read(path).split('\n')
    return new, [o for o in difflib.SequenceMatcher(None, old, [sha(l) for l in new], autojunk = False).get_opcodes() if o[0] != 'equal']


def code_lines(lines):
    return [l.strip() for l in lines if l.strip() and not l.lstrip().startswith('#')]


def unapproved(path):
    new, found = diff(path)
    bad = []
    for tag, i1, i2, j1, j2 in found:
        lines = new[j1:j2]
        code  = code_lines(lines)
        if tag == 'insert' and not code:
            continue
        if path == F14 and tag == 'insert' and code in F14_CODE:
            continue
        if path in OBJ and tag == 'insert' and code == OBJ_CODE:
            continue
        if path == F4C and tag == 'insert' and code[0].startswith('LATER_OBJECTIVE_NAMES = ') and any('autouse = True' in l for l in code):
            continue
        if path == F17E and tag == 'replace' and i2 - i1 == 1 and len(lines) == 1 and lines[0].startswith(
                "    assert sorted(o for o in got if o not in ('--help', '--min-digits')) == sorted(OLD)"):
            continue
        if path == F15I and tag == 'replace' and len(lines) == 1 and "c[0][1].default in ('sparse_categorical_crossentropy', None)" in lines[0] and \
                lines[0].replace("in ('sparse_categorical_crossentropy', None)", "== 'sparse_categorical_crossentropy'").split('   #')[0] == \
                STORED_LINE_TEXT:
            continue
        if path == F15I and tag == 'replace' and i2 - i1 == 1 and len(lines) == 2 and lines[1].lstrip().startswith('None (FEAT-016:') and \
                sha(lines[0].replace(' The loss default may also be', '') + '"""') == STORED[path]['lines'][i1]:
            continue
        bad.append((tag, lines[:3]))
    return bad


@pytest.mark.parametrize('path', [F14, F4C, R4, R6, R8, F17E, F15I])
def test_ac14_the_stored_data_is_that_of_6b19be5(path):
    """AC-14 (data): a 64-hex digest, line digests, and the top-level function names."""
    rec = STORED[path]
    assert len(rec['sha256']) == 64 and len(rec['lines']) > 10


@pytest.mark.parametrize('path', [F14, F4C, R4, R6, R8, F17E, F15I])
def test_ac14_only_the_approved_lines_differ_from_6b19be5(path):
    """AC-14: the file differs from 6b19be5 (it was changed), by approved lines only; its top-level function names at 6b19be5 are still defined."""
    assert sha(common.read(path)) != STORED[path]['sha256'], 'the file is unchanged'
    assert unapproved(path) == []
    now = {n.name for n in ast.parse(common.read(path)).body if isinstance(n, ast.FunctionDef)}
    assert set(STORED[path]['functions']) <= now


def test_ac14_the_feat_014_list_names_exactly_the_two_changed_files():
    """AC-14: the list holds multihead.py and block.py and nothing else, and a comment above it says an approved later task adds names."""
    text  = common.read(F14)
    value = None
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', '') == 'LATER_CHANGES':
            value = ast.literal_eval(node.value)
    assert value == ['ztlearn/dl/layers/attention/multihead.py', 'ztlearn/dl/layers/transformer/block.py'] and 'approv' in text.lower()


@pytest.mark.parametrize('path', OBJ)
def test_ac14_the_objective_filters_leave_out_the_new_names_and_nothing_else(path):
    """AC-14: objective_names() of each of the three suites holds every registry name except the two sparse and the two masked names (the masked objective needs
    integer labels with -1 and is covered by AC-06). Needs the registry to hold the new names, so it fails until the objective exists."""
    from ztlearn.objectives import ObjectiveFunction
    assert set(NEW) <= set(ObjectiveFunction._functions)
    folder = os.path.dirname(os.path.join(common.ROOT, path))
    spec   = importlib.util.spec_from_file_location('probe_' + os.path.basename(folder), os.path.join(common.ROOT, path))
    sys.path.insert(0, folder)
    try:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(folder)
    assert sorted(mod.objective_names()) == sorted(n for n in ObjectiveFunction._functions if n not in NEW + OLD_SPARSE)


def test_ac14_the_feat_004_registry_filter_hides_exactly_the_new_names():
    """AC-14: LATER_OBJECTIVE_NAMES of FEAT-004/conftest.py equals the two names and the fixture is autouse."""
    text, names = common.read(F4C), None
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', '') == 'LATER_OBJECTIVE_NAMES':
            names = ast.literal_eval(node.value)
    assert tuple(names) == NEW and 'autouse = True' in text and 'monkeypatch' in text


def test_ac14_the_example_option_list_test_ignores_exactly_help_and_min_digits():
    """AC-14: the replaced line of FEAT-017 test_example_seq2seq.py ignores exactly --help and --min-digits."""
    line = [l for l in common.read(F17E).split('\n') if 'sorted(OLD)' in l][0]
    assert "('--help', '--min-digits')" in line


def test_ac14_the_feat_015_signature_test_accepts_none_and_keeps_the_other_assertions():
    """AC-14: the replaced line accepts exactly 'sparse_categorical_crossentropy' or None as the default of compile's loss, keeps the optimizer default {}, and
    the test that compile without a loss uses sparse_categorical_crossentropy (a model without pad_token) is still there."""
    text = common.read(F15I)
    assert "c[0][1].default in ('sparse_categorical_crossentropy', None) and c[1][1].default == {}" in text
    assert "assert model.loss == 'sparse_categorical_crossentropy' and model.objective.label_dtype == 'int64'" in text
