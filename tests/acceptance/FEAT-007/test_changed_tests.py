# -*- coding: utf-8 -*-
"""FEAT-007 AC-16: the one locked test file that section 7 lets this task change, tests/acceptance/FEAT-006/test_static_docs.py.

Stored (gen_stored.py, read from commit bafcd41): the sha256 of every line, the names of the top-level test functions and the line range
of the two tests that are removed. The current file must be: every line before the range, exactly; then only blank lines and comment lines
(at least one names FEAT-007 and bafcd41); then every line after the range, exactly. The remaining tests of the file are collected (the
two removed names are not) and pass."""

import hashlib
import json
import os
import re

import pytest

import f7common as common

PATH = 'tests/acceptance/FEAT-006/test_static_docs.py'


def stored():
    with open(os.path.join(common.HERE, 'feat006_static_docs_bafcd41.json')) as f:
        return json.load(f)


def sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def read(path):
    with open(os.path.join(common.ROOT, path), encoding = 'utf-8') as f:
        return f.read()


def problems_of(text, data):
    """ what differs from the file at bafcd41 beyond the removal of the block and the comment in its place """
    lines  = text.split('\n')
    before = data['lines'][:data['block_start']]
    after  = data['lines'][data['block_end']:]
    found  = []
    digests = [sha(l) for l in lines]
    if digests[:len(before)] != before:
        found.append('the lines before the removed tests differ')
    if len(digests) < len(before) + len(after) or digests[len(digests) - len(after):] != after:
        found.append('the lines after the removed tests differ')
        return found
    middle = lines[len(before):len(lines) - len(after)]
    stray  = [l for l in middle if l.strip() and not l.strip().startswith('#')]
    if stray:
        found.append('lines in place of the removed tests that are not comments: {}'.format(stray[:3]))
    joined = '\n'.join(middle)
    if 'FEAT-007' not in joined or 'bafcd41' not in joined:
        found.append('the comment does not name FEAT-007 and bafcd41')
    if not [l for l in middle if l.strip().startswith('#')]:
        found.append('there is no comment in place of the removed tests')
    return found


def test_ac16_the_stored_data_is_that_of_bafcd41():
    """AC-16 (data): the stored file is that of bafcd41, has one digest per line, lists the two removed tests among the test names, and the block range is inside the file."""
    data = stored()
    assert data['commit'] == 'bafcd41' and data['path'] == PATH and len(data['sha256']) == 64
    assert len(data['lines']) > 200 and 0 < data['block_start'] < data['block_end'] < len(data['lines'])
    assert all(name in data['test_names'] for name in data['removed']) and len(data['removed']) == 2
    assert len(data['test_names']) == 15


def test_ac16_the_checker_accepts_the_removal_with_a_comment_and_rejects_the_rest():
    """AC-16 (control of the checker): on a sample, removing the block and putting a comment that names FEAT-007 and bafcd41 in its place passes; an altered line before or after, a deleted line outside the block, a code line in place of the block, a comment that does not name them, and no comment at all fail."""
    old = ['import x', '', 'def keep_1():', '    return 1', '', 'def gone():', '    return 2', '', 'def keep_2():', '    return 3', '']
    data = {'lines': [sha(l) for l in old], 'block_start': 5, 'block_end': 7}
    good = old[:5] + ['# FEAT-007 removed gone, verified at bafcd41'] + old[7:]
    assert problems_of('\n'.join(good), data) == []
    bad = {
        'altered-before': ['import y'] + good[1:],
        'altered-after': good[:-2] + ['    return 4', ''],
        'deleted-outside': good[:3] + good[4:],
        'code-in-place': old[:5] + ['x = 1'] + old[7:],
        'comment-without-names': old[:5] + ['# removed'] + old[7:],
        'block-kept': old,
        'no-comment': old[:5] + [''] + old[7:],
    }
    for label, lines in bad.items():
        assert problems_of('\n'.join(lines), data), label


def test_ac16_the_file_differs_from_bafcd41_only_by_the_removal_of_the_two_tests_and_the_comment():
    """AC-16 / section 7: against the per-line digests of bafcd41, tests/acceptance/FEAT-006/test_static_docs.py is unchanged before and after the two removed tests, and only blank and comment lines stand in their place, the comment naming FEAT-007 and bafcd41."""
    data = stored()
    text = read(PATH)
    assert sha(text) != data['sha256'], 'the file is unchanged'
    assert problems_of(text, data) == []


def test_ac16_the_two_tests_are_gone_and_every_other_test_function_is_still_defined():
    """AC-16: neither removed function is defined in the file any more, and every other top-level test function of bafcd41 still is."""
    import ast
    data = stored()
    tree = ast.parse(read(PATH))
    names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith('test_')]
    assert not [n for n in data['removed'] if n in names]
    assert names == [n for n in data['test_names'] if n not in data['removed']]


def collected(path):
    proc = common.run(common.pytest_cmd([path], ['--collect-only']), timeout = 600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-1500:]
    return [l.strip() for l in proc.stdout.splitlines() if '::' in l]


def test_ac16_pytest_collects_the_remaining_tests_and_not_the_removed_ones():
    """AC-16: pytest --collect-only on the file lists every remaining test function of bafcd41 (parametrised ones included) and neither of the two removed ones."""
    data = stored()
    ids = collected(PATH)
    bases = {re.split(r'::', i)[-1].split('[')[0] for i in ids}
    assert bases == {n for n in data['test_names'] if n not in data['removed']}
    assert len(ids) >= len(bases)


def test_ac16_the_remaining_tests_of_the_file_pass_when_run_by_pytest():
    """AC-16: running the file in its own pytest process passes: at least one test run and nothing failed, errored or skipped."""
    proc = common.run(common.pytest_cmd([PATH]), timeout = 1800)
    last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ''
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-1000:]
    assert 'passed' in last and 'failed' not in last and 'error' not in last and 'skipped' not in last, last
