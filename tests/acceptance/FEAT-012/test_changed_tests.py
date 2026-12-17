# -*- coding: utf-8 -*-
"""FEAT-012 AC-13: the changed locked tests of spec section 7, against the per-line sha256 digests of the files at commit ae180a0
(locked_files_ae180a0.json, made by gen_stored.py from `git show`).

FEAT-005 test_attn_structure.py: every line outside test_ac04_constructor_signatures_and_defaults is unchanged, the set and order of the top-level
function names is unchanged, inside that test the first two names and defaults of MultiHeadAttention are compared (names[:2]), the check of
Attention is unchanged, and the docstring says that later arguments are tolerated (checked on stand-in classes with more, fewer and changed
arguments).
FEAT-006 test_structure.py: every line outside test_ac01_constructor_signatures_and_defaults is unchanged, the set and order of the top-level
function names is unchanged, inside that test the first seven names and defaults of TransformerBlock are compared with the present list, the other
three classes are compared exactly as before, and the docstring says that later arguments are tolerated (stand-in classes again).
FEAT-009 test_changed_tests.py: every line outside the test that pins the wording of the FEAT-006 test (test_ac12_the_structure_file_has_the_same_
top_level_functions_and_the_named_test_changed_only_in_two_places) is unchanged, the set of top-level function names is unchanged, and the file
passes as a whole against the FEAT-006 test in its new form. No cap on the number of changed lines is written here."""

import ast
import difflib
import hashlib
import importlib.util
import json
import os
import re
import sys

import pytest

import f12common as common

ROOT = common.ROOT

FEAT005 = 'tests/acceptance/FEAT-005/test_attn_structure.py'
FEAT006 = 'tests/acceptance/FEAT-006/test_structure.py'
FEAT009 = 'tests/acceptance/FEAT-009/test_changed_tests.py'
NAMED5  = 'test_ac04_constructor_signatures_and_defaults'
NAMED6  = 'test_ac01_constructor_signatures_and_defaults'
NAMED9  = 'test_ac12_the_structure_file_has_the_same_top_level_functions_and_the_named_test_changed_only_in_two_places'


def stored():
    with open(os.path.join(common.HERE, 'locked_files_ae180a0.json')) as f:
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


OLD_SAMPLE = ['import x', '', 'def keep():', '    return 1', '', 'def named():', '    a = 1', '    return a', '', 'def other():', '    return 3', '']


def test_ac13_the_range_checker_accepts_changes_inside_and_rejects_the_rest():
    """AC-13 (control of the checker): changes inside the range pass; an altered line before or after it, a deleted line outside it and an
    inserted line outside it fail."""
    dig = [sha(l) for l in OLD_SAMPLE]
    assert outside(dig, '\n'.join(OLD_SAMPLE[:6] + ['    a = 2', '    b = 3'] + OLD_SAMPLE[7:]), 6, 8) == []
    s = OLD_SAMPLE
    for label, lines in {'before': ['import y'] + s[1:], 'after': s[:-2] + ['    return 4', ''], 'deleted': s[:3] + s[4:],
                         'inserted-outside': s[:10] + ['    y = 1'] + s[10:]}.items():
        assert outside(dig, '\n'.join(lines), 6, 8), label


def test_ac13_the_stored_digests_are_those_of_ae180a0():
    """AC-13 (data): the stored file has the three paths, each with a whole-file sha256, one digest per line (more than 50 lines each), the
    names of the top-level functions and the line range of the named test, which is one of its functions."""
    data = stored()
    assert sorted(data) == sorted([FEAT005, FEAT006, FEAT009])
    for path, name in ((FEAT005, NAMED5), (FEAT006, NAMED6), (FEAT009, NAMED9)):
        rec = data[path]
        assert len(rec['sha256']) == 64 and len(rec['lines']) > 50 and name in rec['functions'], path
        assert rec['test']['name'] == name and 0 < rec['test']['first_line'] < rec['test']['last_line'] < len(rec['lines']), path


@pytest.mark.parametrize('path', [FEAT005, FEAT006])
def test_ac13_the_two_structure_files_changed_only_inside_the_named_test_and_keep_their_functions(path):
    """AC-13: against the per-line digests of ae180a0 the file differs from it (the change exists), every changed, inserted or deleted line
    lies inside the named test (its line range at ae180a0), and the top-level function names, in order, are those of ae180a0."""
    rec  = stored()[path]
    text = read(path)
    assert sha(text) != rec['sha256'], 'the file is unchanged'
    assert outside(rec['lines'], text, rec['test']['first_line'], rec['test']['last_line']) == []
    assert functions(text) == rec['functions']


def test_ac13_the_feat_009_file_changed_only_inside_the_test_that_pins_the_wording_and_keeps_its_functions():
    """AC-13 / spec section 7: against the per-line digests of ae180a0 every changed, inserted or deleted line of FEAT-009
    test_changed_tests.py lies inside the test that pins the wording of the FEAT-006 test (its line range at ae180a0) - the file may also be
    unchanged, when the FEAT-006 test keeps the old count of altered lines - and the set and order of the top-level function names is that of
    ae180a0."""
    rec  = stored()[FEAT009]
    text = read(FEAT009)
    assert outside(rec['lines'], text, rec['test']['first_line'], rec['test']['last_line']) == []
    assert functions(text) == rec['functions']


def test_ac13_the_feat_005_test_compares_the_first_two_names_and_keeps_the_attention_check():
    """AC-13 / section 7: the named FEAT-005 test compares list(m)[:2] of MultiHeadAttention with ['num_heads', 'causal'] and the two
    defaults (num_heads has none, causal False), no longer compares the whole list, keeps the exact check of Attention (['units',
    'causal'], defaults None and False), and its docstring says that arguments added after causal are tolerated."""
    text = read(FEAT005)
    node = named_node(text, NAMED5)
    body = ast.get_source_segment(text, node)
    doc  = ast.get_docstring(node) or ''
    assert 'tolerated' in doc and 'causal' in doc and 'num_heads' in doc
    assert "list(m)[:2] == ['num_heads', 'causal']" in body and "list(m) == ['num_heads', 'causal']" not in body
    assert "m['num_heads'].default is inspect.Parameter.empty" in body and "m['causal'].default is False" in body
    assert "list(a) == ['units', 'causal']" in body and "a['units'].default is None" in body and "a['causal'].default is False" in body


def test_ac13_the_feat_006_test_compares_the_first_seven_names_and_keeps_the_other_classes_exact():
    """AC-13 / section 7: the named FEAT-006 test keeps the expected list of TransformerBlock (seven names and defaults, ending with
    ('feed_forward', None)) and the lists of the other three classes, takes the first seven entries for TransformerBlock only, keeps the
    comparison `got == want` for every class and the check that the default of dropout is a float, and its docstring says that later
    arguments are tolerated."""
    text = read(FEAT006)
    node = named_node(text, NAMED6)
    body = ast.get_source_segment(text, node)
    doc  = ast.get_docstring(node) or ''
    assert 'tolerated' in doc and 'feed_forward' in doc and 'seven' in doc
    assert re.search(r"\('normalization', 'layer'\),\s*\('feed_forward', None\)\]", body)
    assert "FeedForward: [('units', None), ('activation', 'gelu')]" in body and 'PositionalEmbedding: [(\'max_length\', None)]' in body
    assert 'PositionalEncoding: []' in body and 'assert got == want' in body and 'type(default) is want' in body
    assert '[:7]' in body


def run_with(monkeypatch, relative, name, replace):
    """ run the named test of the locked file with the classes in `replace` ({name: class}) put in ztlearn.dl.layers """
    mod = load(relative, 'feat012_view_of_' + os.path.basename(relative).replace('.py', ''))
    from ztlearn.dl import layers
    for cls_name, cls in replace.items():
        monkeypatch.setattr(layers, cls_name, cls)
    getattr(mod, name)()


def stand_in(source):
    scope = {}
    exec(source, scope)
    return scope['Stand']


MHA_OK  = 'class Stand:\n    def __init__(self, num_heads, causal = False{}):\n        pass\n'
BLOCK   = ('class Stand:\n    def __init__(self, num_heads, units = None, activation = {act}, dropout = {drop}, causal = False, '
           'normalization = {norm}, feed_forward = None{extra}):\n        pass\n')


def block(extra = '', act = "'gelu'", drop = '0.0', norm = "'layer'"):
    return stand_in(BLOCK.format(extra = extra, act = act, drop = drop, norm = norm))


def test_ac13_the_feat_005_test_tolerates_later_arguments_of_multi_head_attention(monkeypatch):
    """AC-13: on stand-in classes the named FEAT-005 test passes for MultiHeadAttention(num_heads, causal = False) and with one or two more
    arguments after causal (rotary = False, scale = 1)."""
    for extra in ('', ', rotary = False', ', rotary = False, scale = 1'):
        run_with(monkeypatch, FEAT005, NAMED5, {'MultiHeadAttention': stand_in(MHA_OK.format(extra))})


@pytest.mark.parametrize('label, source', [
    ('causal-default-true', 'class Stand:\n    def __init__(self, num_heads, causal = True):\n        pass\n'),
    ('renamed-second', 'class Stand:\n    def __init__(self, num_heads, masked = False):\n        pass\n'),
    ('missing-causal', 'class Stand:\n    def __init__(self, num_heads):\n        pass\n'),
    ('swapped', 'class Stand:\n    def __init__(self, causal = False, num_heads = 1):\n        pass\n'),
    ('num-heads-default', 'class Stand:\n    def __init__(self, num_heads = 2, causal = False):\n        pass\n'),
    ('new-before-causal', 'class Stand:\n    def __init__(self, num_heads, rotary = False, causal = False):\n        pass\n')])
def test_ac13_the_feat_005_test_still_rejects_a_changed_removed_renamed_or_reordered_argument(monkeypatch, label, source):
    """AC-13 (strength): the named FEAT-005 test fails on a stand-in MultiHeadAttention whose second argument has another default, another
    name, is missing, whose first two are swapped, whose first has a default, or that has a new argument before causal."""
    with pytest.raises(AssertionError):
        run_with(monkeypatch, FEAT005, NAMED5, {'MultiHeadAttention': stand_in(source)})


def test_ac13_the_feat_005_test_still_checks_attention_exactly(monkeypatch):
    """AC-13 (strength): an extra argument on Attention makes the named FEAT-005 test fail (the check of Attention is unchanged)."""
    attention = stand_in('class Stand:\n    def __init__(self, units = None, causal = False, rotary = False):\n        pass\n')
    with pytest.raises(AssertionError):
        run_with(monkeypatch, FEAT005, NAMED5, {'Attention': attention, 'MultiHeadAttention': stand_in(MHA_OK.format(''))})


def test_ac13_the_feat_006_test_tolerates_later_arguments_of_transformer_block(monkeypatch):
    """AC-13: on stand-in classes the named FEAT-006 test passes for the seven arguments of TransformerBlock and with one, two or three
    more arguments after feed_forward."""
    for extra in ('', ', rotary = False', ', rotary = False, tie = None', ', rotary = False, a = 1, b = 2'):
        run_with(monkeypatch, FEAT006, NAMED6, {'TransformerBlock': block(extra)})


@pytest.mark.parametrize('label, kwargs', [('activation', dict(act = "'relu'")), ('dropout', dict(drop = '0.1')), ('normalization', dict(norm = "'rms'"))])
def test_ac13_the_feat_006_test_still_rejects_a_changed_default(monkeypatch, label, kwargs):
    """AC-13 (strength): the named FEAT-006 test fails on a stand-in TransformerBlock whose default of activation, dropout or normalization
    differs from the expected one (no expected default was removed)."""
    with pytest.raises(AssertionError):
        run_with(monkeypatch, FEAT006, NAMED6, {'TransformerBlock': block(**kwargs)})


def test_ac13_the_feat_006_test_still_rejects_a_missing_renamed_or_reordered_argument(monkeypatch):
    """AC-13 (strength): the named FEAT-006 test fails on a stand-in TransformerBlock without feed_forward (six arguments), with the seventh
    renamed, with a new argument put before feed_forward, and with an integer default of dropout."""
    six = stand_in('class Stand:\n    def __init__(self, num_heads, units = None, activation = "gelu", dropout = 0.0, causal = False, normalization = "layer"):\n        pass\n')
    renamed = stand_in(BLOCK.format(extra = '', act = "'gelu'", drop = '0.0', norm = "'layer'").replace('feed_forward', 'network'))
    reordered = stand_in(BLOCK.format(extra = '', act = "'gelu'", drop = '0.0', norm = "'layer'").replace('normalization = \'layer\', feed_forward = None',
                                                                                                          "rotary = False, normalization = 'layer', feed_forward = None"))
    integer = block(drop = '0')
    for cls in (six, renamed, reordered, integer):
        with pytest.raises(AssertionError):
            run_with(monkeypatch, FEAT006, NAMED6, {'TransformerBlock': cls})


def test_ac13_the_feat_006_test_still_checks_the_other_three_classes_exactly(monkeypatch):
    """AC-13 (strength): one more argument on FeedForward, PositionalEmbedding or PositionalEncoding makes the named FEAT-006 test fail (the
    three lists are compared exactly as before)."""
    extras = {'FeedForward': 'class Stand:\n    def __init__(self, units = None, activation = "gelu", extra = 1):\n        pass\n',
              'PositionalEmbedding': 'class Stand:\n    def __init__(self, max_length = None, extra = 1):\n        pass\n',
              'PositionalEncoding': 'class Stand:\n    def __init__(self, extra = 1):\n        pass\n'}
    for name, source in extras.items():
        with pytest.raises(AssertionError):
            run_with(monkeypatch, FEAT006, NAMED6, {'TransformerBlock': block(), name: stand_in(source)})


@pytest.mark.parametrize('path, name', [(FEAT005, NAMED5), (FEAT006, NAMED6)], ids = ['FEAT-005', 'FEAT-006'])
def test_ac13_the_named_test_passes_against_the_real_classes_when_run_by_pytest(path, name):
    """AC-13: the named test passes in its own pytest process against the real classes (which now have the argument rotary): exactly one
    test run, nothing failed, errored or skipped."""
    proc = common.run(common.pytest_cmd([path], ['-k', name]), timeout = 1800)
    last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ''
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-1000:]
    assert '1 passed' in last and 'failed' not in last and 'error' not in last and 'skipped' not in last, last


def test_ac13_the_changed_feat_009_file_passes_as_a_whole_in_its_own_process():
    """AC-13: tests/acceptance/FEAT-009/test_changed_tests.py passes as a whole (not the slow tests) in its own pytest process against the
    FEAT-006 test in its new form, nothing failed, errored or skipped."""
    proc = common.run(common.pytest_cmd([FEAT009], ['-m', 'not slow']), timeout = 1800)
    last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ''
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-1000:]
    assert 'passed' in last and 'failed' not in last and 'error' not in last and 'skipped' not in last, last
