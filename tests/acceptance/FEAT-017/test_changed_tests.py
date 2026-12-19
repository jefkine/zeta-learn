# -*- coding: utf-8 -*-
"""FEAT-017 AC-09: the changed locked tests. Two locked test files pin library files by digest and would fail for the files this task changes
(spec section 7); each gets the smallest change, shown to the human for approval (Gate A) in the report of the acceptance-test author:

 * tests/acceptance/REL-001/test_unchanged.py (D6 (a)): an explicit list LATER_CHANGES inside the test naming ztlearn/__init__.py,
   ztlearn/dl/models/trainer.py and ztlearn/utils/time_deco_utils.py, with a comment that an approved later task adds names, and one changed line:
   the changed-file comprehension skips the names of the list. Every other file stays pinned to 103e62e.
 * tests/acceptance/FEAT-015/test_unchanged.py: an explicit list LATER_CHANGES naming ztlearn/dl/models/trainer.py (a comment says that an
   approved later task adds names) and three inserted lines at the start of the byte-identical test: for a file of the list the test only asserts
   that the file exists, and returns (the test keeps its 13 parametrised cases and their names, so its result line is unchanged). The stored data
   (files_5182212.json, 13 digests) is not changed.

Checked, against the per-line digests of the files at ca25cee (locked_files_ca25cee.json, made by gen_stored.py): the only differences are exactly
the inserted comment and list lines and, in REL-001, the one replaced line (it differs from the old one only by the added clause) and, in FEAT-015,
the three inserted lines; the lists hold
exactly the approved names; and, on a temporary copy outside the repository, the relaxed pin still fails when any other pinned file changes (or
when an allowed file is missing) and passes when an allowed file changes. No cap is written on later inserted lines of other tasks: a later task's
own test adds its names with its own approval."""

import ast
import os
import re
import shutil

import pytest

import f17common as common

STORED = common.stored('locked_files_ca25cee.json')

REL    = 'tests/acceptance/REL-001/test_unchanged.py'
F15    = 'tests/acceptance/FEAT-015/test_unchanged.py'
# later tasks add names with their own approval: REFAC-011 (gpt.py, choice.py) and FEAT-016 (the attention, block, decoder, encoder-decoder, transformer, objectives and tokenizer files)
APPROVED = {REL: ['ztlearn/__init__.py', 'ztlearn/dl/models/trainer.py', 'ztlearn/utils/time_deco_utils.py', 'ztlearn/dl/models/gpt.py', 'ztlearn/dl/models/choice.py', 'ztlearn/dl/layers/attention/multihead.py', 'ztlearn/dl/layers/attention/cross.py', 'ztlearn/dl/layers/transformer/block.py', 'ztlearn/dl/layers/transformer/decoder.py', 'ztlearn/dl/layers/transformer/encoder_decoder.py', 'ztlearn/dl/models/transformer.py', 'ztlearn/objectives.py', 'ztlearn/utils/tokenizer.py'],
            F15: ['ztlearn/dl/models/trainer.py', 'ztlearn/dl/models/gpt.py', 'ztlearn/dl/layers/attention/multihead.py', 'ztlearn/dl/layers/attention/cross.py', 'ztlearn/dl/layers/transformer/block.py', 'ztlearn/dl/layers/transformer/decoder.py']}
# the replaced line of the REL-001 file: new text -> old text (undo the approved change; the digest of the result must be the stored one)
UNDO = {REL: lambda s: s.replace(' and p not in LATER_CHANGES and ', ' and ', 1)}
# the three lines inserted in the FEAT-015 test
BODY_F15 = ['    if path in LATER_CHANGES:', '        assert os.path.isfile(os.path.join(ROOT, path)), path', '        return']


def later_changes(path):
    for node in ast.parse(common.read(path)).body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', '') == 'LATER_CHANGES' for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError('{} has no LATER_CHANGES list'.format(path))


def problems(path, text = None):
    """ what differs from the approved change: a list of messages (empty when only the approved lines differ) """
    old   = STORED[path]['lines']
    text  = common.read(path) if text is None else text
    ops   = common.line_diff(old, text)
    found = []
    if len(ops) == 1 and ops[0][0] == 'replace' and ops[0][1] == ops[0][2] and len(ops[0][3]) > 1:
        # the inserted lines directly precede the replaced line, so the diff reports one replacement: split it (the last new line replaces the old line)
        tag, first, last, new = ops[0]
        ops = [('insert', first, first - 1, new[:-1]), ('replace', first, last, new[-1:])]
    if len(ops) != 2:
        return ['{} differences from ca25cee, expected 2: {}'.format(len(ops), [(o[0], o[1], o[2]) for o in ops])]
    insert, replace = ops
    if path == F15:
        if replace[0] != 'insert' or replace[3] != BODY_F15:
            found.append('the second difference is not the approved three lines: {}'.format(replace[3]))
        replace = None
    if insert[0] != 'insert':
        found.append('the first difference is a {}, not an insertion'.format(insert[0]))
    else:
        body = [l for l in insert[3] if l.strip()]
        if not any(l.startswith('#') for l in body):
            found.append('the inserted lines have no comment')
        if sum(1 for l in body if not l.startswith('#')) != 1 or not body[-1].startswith('LATER_CHANGES = ['):
            found.append('the inserted lines are not comment lines and one LATER_CHANGES line: {}'.format(body))
    if replace is None:
        pass
    elif replace[0] != 'replace' or replace[1] != replace[2] or len(replace[3]) != 1:
        found.append('the second difference is not one replaced line: {}'.format(replace[:3]))
    else:
        undone = UNDO[path](replace[3][0])
        if common.sha(undone) != old[replace[1] - 1]:
            found.append('the replaced line differs from the old one by more than the approved clause: {!r}'.format(replace[3][0]))
    return found


def test_ac09_the_stored_data_is_that_of_ca25cee():
    """AC-09 (data): the stored file has the two paths, each with a 64-hex sha256, one digest per line (more than 50) and the top-level function names; the stored REL-001 file has the three digests-comparison tests."""
    assert sorted(STORED) == sorted([REL, F15])
    for path, rec in STORED.items():
        assert len(rec['sha256']) == 64 and len(rec['lines']) > 50 and rec['functions'], path
    assert STORED[REL]['functions'][:3] == ['stored_files', 'current_files', 'test_ac05_the_stored_digests_are_those_of_103e62e']


def test_ac09_the_checker_accepts_the_approved_change_and_rejects_others():
    """AC-09 (control of the checker): on a sample of the REL-001 file with the approved change the checker reports nothing; an extra changed line, a missing list, a changed other line and a widened clause are reported."""
    path = REL
    real = common.read(path)
    assert problems(path, real) == []
    old_line = [l for l in real.split('\n') if ' and p not in LATER_CHANGES and ' in l][0]
    assert problems(path, real.replace(old_line, old_line.replace(' and p not in LATER_CHANGES and ', ' and ', 1))), 'the old clause alone was accepted'
    assert problems(path, real.replace(old_line, old_line + ' or True'))
    assert problems(path, real.replace('def current_files', '# x\ndef current_files'))
    assert problems(path, real.replace("assert len(files) >= 100", "assert len(files) >= 1"))


@pytest.mark.parametrize('path', [REL, F15])
def test_ac09_only_the_approved_lines_differ_from_ca25cee(path):
    """AC-09: against the per-line digests of ca25cee the file differs by one insertion (comment lines and one LATER_CHANGES line) and, in REL-001, one replaced line (it differs from the old one only by the approved clause) or, in FEAT-015, three inserted lines; the whole file differs from ca25cee and the top-level function names are unchanged."""
    assert common.sha(common.read(path)) != STORED[path]['sha256'], 'the file is unchanged'
    assert problems(path) == []
    assert [n.name for n in ast.parse(common.read(path)).body if isinstance(n, ast.FunctionDef)] == STORED[path]['functions']


@pytest.mark.parametrize('path', [REL, F15])
def test_ac09_the_allow_list_names_exactly_the_approved_files(path):
    """AC-09: LATER_CHANGES is a literal list of exactly the approved names (REL-001: ztlearn/__init__.py, trainer.py, time_deco_utils.py; FEAT-015: trainer.py), and the comment above it says that an approved later task adds names."""
    assert later_changes(path) == APPROVED[path]
    text = common.read(path)
    block = text[:text.index('LATER_CHANGES = [')]
    comment = ' '.join(l for l in block.split('\n')[-4:] if l.startswith('#')).lower()
    assert 'later task' in comment and 'approv' in comment, comment


# ------------------------------------------------------------------ the relaxed pins on a temporary copy

def make_copy(tmp_path, suite, library_files):
    """ a copy of the suite folder, of pytest.ini and of the given library files (relative paths) under tmp_path; returns the copy's root """
    root = str(tmp_path / 'copy')
    shutil.copytree(os.path.join(common.ROOT, 'tests', 'acceptance', suite), os.path.join(root, 'tests', 'acceptance', suite), ignore = shutil.ignore_patterns('__pycache__'))
    shutil.copy(os.path.join(common.ROOT, 'pytest.ini'), os.path.join(root, 'pytest.ini'))
    for rel in library_files:
        os.makedirs(os.path.dirname(os.path.join(root, rel)), exist_ok = True)
        shutil.copy(os.path.join(common.ROOT, rel), os.path.join(root, rel))
    return root


def library_py_files():
    out = []
    for base, dirs, names in os.walk(os.path.join(common.ROOT, 'ztlearn')):
        dirs[:] = [d for d in dirs if d != '__pycache__']
        out += [os.path.relpath(os.path.join(base, n), common.ROOT) for n in names if n.endswith('.py')]
    return out


def append(root, rel):
    with open(os.path.join(root, rel), 'a') as f:
        f.write('\n# changed in the copy\n')


def pytest_in(root, target, extra = ()):
    proc = common.run(common.pytest_cmd([target], ['-c', os.path.join(root, 'pytest.ini'), '--rootdir', root, '--import-mode=importlib'] + list(extra)), root = root, timeout = 600)
    code, out, err = common.text_of(proc)
    return code, out.strip().splitlines()[-1] if out.strip() else err[-500:], out


REL_FILE = 'tests/acceptance/REL-001/test_unchanged.py'
REL_TEST = REL_FILE + '::test_ac05_every_library_file_except_the_version_module_has_its_sha256_of_103e62e'


def rel_files():
    import json
    with open(os.path.join(common.ROOT, 'tests', 'acceptance', 'REL-001', 'files_103e62e.json')) as f:
        return [p for p in json.load(f) if p != '__version_lines__']


def test_ac09_rel001_the_pin_passes_on_a_pristine_copy_and_when_an_allowed_file_changes(tmp_path):
    """AC-09: on a copy of the working tree's library, the REL-001 digest test passes as it is and still passes after each of the three allowed files has a line appended."""
    root = make_copy(tmp_path, 'REL-001', rel_files())
    code, last, out = pytest_in(root, REL_TEST)
    assert code == 0 and '1 passed' in last, out[-1500:]
    for rel in APPROVED[REL]:
        append(root, rel)
    code, last, out = pytest_in(root, REL_TEST)
    assert code == 0 and '1 passed' in last, out[-1500:]


@pytest.mark.parametrize('rel', ['ztlearn/backend/numpy_backend.py', 'ztlearn/dl/models/decisions.py', 'ztlearn/utils/__init__.py', 'ztlearn/dl/models/sequential.py',
                                 'ztlearn/dl/models/__init__.py', 'ztlearn/differentiation/__init__.py'])
def test_ac09_rel001_the_pin_still_fails_when_another_pinned_file_changes(tmp_path, rel):
    """AC-09: on a copy, a line appended to any other pinned file (backend, GPT, utils, Sequential, ...) makes the REL-001 digest test fail, while the allowed files changed too."""
    root = make_copy(tmp_path, 'REL-001', rel_files())
    for allowed in APPROVED[REL]:
        append(root, allowed)
    append(root, rel)
    code, last, out = pytest_in(root, REL_TEST)
    assert code != 0 and '1 failed' in last, out[-1500:]


def test_ac09_rel001_the_pin_still_fails_when_an_allowed_file_is_missing(tmp_path):
    """AC-09: on a copy, deleting one of the allowed files still fails the REL-001 test (the list excuses a changed file, not a missing one)."""
    root = make_copy(tmp_path, 'REL-001', rel_files())
    os.remove(os.path.join(root, 'ztlearn/utils/time_deco_utils.py'))
    code, last, out = pytest_in(root, REL_TEST)
    assert code != 0 and '1 failed' in last, out[-1500:]


F15_FILE = 'tests/acceptance/FEAT-015/test_unchanged.py'
F15_TEST = F15_FILE + '::test_ac10_the_listed_files_are_byte_identical_to_5182212'


def test_ac09_feat015_the_pin_passes_when_trainer_changes_and_fails_when_another_listed_file_changes(tmp_path):
    """AC-09: on a copy of the library, the FEAT-015 byte-identical tests give 13 passed as they are and with a line appended to trainer.py, and 1 failed (12 passed) with a line appended to gpt.py as well; with a line appended to sequential.py instead, also 1 failed."""
    root = make_copy(tmp_path, 'FEAT-015', library_py_files())
    code, last, out = pytest_in(root, F15_FILE, ['-k', 'byte_identical'])
    assert code == 0 and last.startswith('13 passed'), out[-1500:]
    append(root, 'ztlearn/dl/models/trainer.py')
    code, last, out = pytest_in(root, F15_FILE, ['-k', 'byte_identical'])
    assert code == 0 and last.startswith('13 passed'), out[-1500:]
    append(root, 'ztlearn/dl/models/decisions.py')
    code, last, out = pytest_in(root, F15_FILE, ['-k', 'byte_identical'])
    assert code != 0 and last.startswith('1 failed, 12 passed'), out[-1500:]
    shutil.copy(os.path.join(common.ROOT, 'ztlearn/dl/models/decisions.py'), os.path.join(root, 'ztlearn/dl/models/decisions.py'))
    append(root, 'ztlearn/dl/models/sequential.py')
    code, last, out = pytest_in(root, F15_FILE, ['-k', 'byte_identical'])
    assert code != 0 and last.startswith('1 failed, 12 passed'), out[-1500:]


def test_ac09_feat015_the_stored_data_still_has_thirteen_digests_including_trainer():
    """AC-09: the stored files_5182212.json is not changed: 13 digests, trainer.py among them (the allow-list is in the test, not in the data)."""
    import json
    with open(os.path.join(common.ROOT, 'tests', 'acceptance', 'FEAT-015', 'files_5182212.json')) as f:
        data = json.load(f)
    assert len(data) == 13 and 'ztlearn/dl/models/trainer.py' in data
