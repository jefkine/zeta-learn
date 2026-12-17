# -*- coding: utf-8 -*-
"""FEAT-010 AC-11: the one changed locked test of spec section 7, tests/acceptance/FEAT-007/test_structure.py, against the per-line sha256
digests of the file at commit f30bf15 (structure_f30bf15.json, made by gen_stored.py from `git show`): every changed, inserted or deleted line
lies inside the named test (its line range at f30bf15), the list of top-level function names is unchanged, the named test names the two new
arguments and FEAT-010, and it passes when run by pytest in its own process. No cap is put on the number of changed lines inside the test."""

import ast
import difflib
import hashlib
import json
import os
import re

import f10common as common

PATH  = 'tests/acceptance/FEAT-007/test_structure.py'
NAMED = 'test_ac01_the_constructor_signature_and_defaults_are_those_of_section_4'


def stored():
    with open(os.path.join(common.HERE, 'structure_f30bf15.json')) as f:
        return json.load(f)


def sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def read(path):
    with open(os.path.join(common.ROOT, path), encoding = 'utf-8') as f:
        return f.read()


def changes(old_digests, new_text):
    new_digests = [sha(l) for l in new_text.split('\n')]
    ops = difflib.SequenceMatcher(None, old_digests, new_digests, autojunk = False).get_opcodes()
    return [op for op in ops if op[0] != 'equal']


def outside(ops, first, last):
    """ the changes that are not inside the old lines first..last (1-based, inclusive); an insertion at the edge of the range does not count """
    bad = []
    for tag, i1, i2, j1, j2 in ops:
        inside = first - 1 <= i1 and i2 <= last and (i1 < i2 or first <= i1 < last)
        if not inside:
            bad.append((tag, i1 + 1, i2))
    return bad


def test_ac11_the_stored_data_is_that_of_f30bf15():
    """AC-11 (data): the stored file is that of f30bf15, has one digest per line, the named test is one of the top-level functions and its
    range is inside the file."""
    data = stored()
    assert data['path'] == PATH and len(data['sha256']) == 64 and len(data['lines']) > 100
    assert NAMED in data['functions'] and data['test']['name'] == NAMED
    assert 0 < data['test']['first_line'] < data['test']['last_line'] < len(data['lines'])


def test_ac11_the_checker_accepts_changes_inside_the_range_and_rejects_the_rest():
    """AC-11 (control of the checker): on a sample, an altered line and an inserted line inside the range pass; an altered line before or
    after, a deleted line outside, and an inserted line outside fail."""
    old = ['import x', '', 'def keep():', '    return 1', '', 'def named():', '    a = 1', '    return a', '', 'def other():', '    return 3', '']
    dig = [sha(l) for l in old]
    first, last = 6, 8
    assert outside(changes(dig, '\n'.join(old[:6] + ['    a = 2', '    b = 3'] + old[7:])), first, last) == []
    for label, lines in {'before': ['import y'] + old[1:], 'after': old[:-2] + ['    return 4', ''], 'deleted': old[:3] + old[4:],
                         'inserted-outside': old[:10] + ['    y = 1'] + old[10:]}.items():
        assert outside(changes(dig, '\n'.join(lines)), first, last), label


def test_ac11_the_file_changed_only_inside_the_named_test():
    """AC-11 / section 7: against the per-line digests of f30bf15 the file differs from it (the change exists) and every changed, inserted or
    deleted line lies inside test_ac01_the_constructor_signature_and_defaults_are_those_of_section_4 (its line range at f30bf15); every line
    outside it is unchanged."""
    data = stored()
    text = read(PATH)
    assert sha(text) != data['sha256'], 'the file is unchanged'
    ops = changes(data['lines'], text)
    assert ops, 'no change'
    assert outside(ops, data['test']['first_line'], data['test']['last_line']) == []


def test_ac11_the_set_and_order_of_the_top_level_functions_is_unchanged():
    """AC-11: the top-level function names of the file, in order, are those of f30bf15 (no test added, removed or renamed)."""
    data = stored()
    tree = ast.parse(read(PATH))
    assert [n.name for n in tree.body if isinstance(n, ast.FunctionDef)] == data['functions']


def test_ac11_the_named_test_names_the_two_arguments_and_feat_010_and_keeps_its_checks():
    """AC-11: the docstring of the named test names num_experts, expert_top_k and FEAT-010; the expected name list ends with 'num_experts',
    'expert_top_k'; the expected defaults hold 'num_experts': None and 'expert_top_k': None; the test still asserts the names, the absence of a
    default for the first five arguments and the float default of dropout."""
    text = read(PATH)
    node = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == NAMED][0]
    doc  = ast.get_docstring(node) or ''
    for word in ('num_experts', 'expert_top_k', 'FEAT-010'):
        assert word in doc, word
    body = ast.get_source_segment(text, node)
    assert re.search(r"'layer_prefix',\s*'num_experts',\s*'expert_top_k'\]", body)
    assert re.search(r"'num_experts': None,\s*'expert_top_k': None\}", body)
    assert 'assert names[:15] == [' in body and 'inspect.Parameter.empty' in body and "isinstance(defaults['dropout'], float)" in body


def test_ac11_the_named_test_passes_when_run_by_pytest():
    """AC-11: FEAT-007 test_structure.py -k the named test passes in its own pytest process (the new arguments exist, last, with default None):
    exactly one test run, nothing failed, errored or skipped."""
    proc = common.run(common.pytest_cmd([PATH], ['-k', NAMED]), timeout = 1800)
    last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ''
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-1000:]
    assert '1 passed' in last and 'failed' not in last and 'error' not in last and 'skipped' not in last, last
