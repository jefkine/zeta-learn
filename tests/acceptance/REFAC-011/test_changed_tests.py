# -*- coding: utf-8 -*-
"""REFAC-011 AC-07: the changed locked tests. Four locked test files pin gpt.py or choice.py (or the list of files that may change) and would fail for
the files this task changes; each gets the smallest change, shown to the human for approval at Gate A:

 * tests/acceptance/REL-001/test_unchanged.py and tests/acceptance/FEAT-015/test_unchanged.py: the existing LATER_CHANGES list gains names (REFAC-011:
   gpt.py and, for REL-001, choice.py) and comment lines; every other file stays pinned.
 * tests/acceptance/FEAT-017/test_static_docs.py: an explicit LATER_CHANGES list and one changed line (the comprehension skips the names of the list).
 * tests/acceptance/FEAT-017/test_changed_tests.py: its APPROVED lists follow the two lists above, and the copies that must still fail are changed
   from gpt.py to decisions.py (gpt.py is allowed now).
The edits of the same files made for FEAT-016 are tolerated: the lists may hold the names that FEAT-016 adds (the combined, approved set) and nothing else.
Checked against the per-line digests of the files at 6b19be5 (locked_files_6b19be5.json, made by gen_stored.py): only inserted comment / blank / list
lines and the approved replaced lines differ; and, on a temporary copy outside the repository, each relaxed pin still fails when any other pinned
file changes and passes when an allowed file changes."""

import ast
import difflib
import hashlib
import os
import shutil
import subprocess
import sys

import pytest

import r11common as common

STORED = common.stored('locked_files_6b19be5.json')
REL    = 'tests/acceptance/REL-001/test_unchanged.py'
F15    = 'tests/acceptance/FEAT-015/test_unchanged.py'
F17S   = 'tests/acceptance/FEAT-017/test_static_docs.py'
F17C   = 'tests/acceptance/FEAT-017/test_changed_tests.py'

FEAT016_LIB = ['ztlearn/dl/layers/attention/multihead.py', 'ztlearn/dl/layers/attention/cross.py', 'ztlearn/dl/layers/transformer/block.py',
               'ztlearn/dl/layers/transformer/decoder.py', 'ztlearn/dl/layers/transformer/encoder_decoder.py', 'ztlearn/dl/models/transformer.py',
               'ztlearn/objectives.py', 'ztlearn/utils/tokenizer.py']
REFAC011_LIB = ['ztlearn/dl/models/gpt.py', 'ztlearn/dl/models/choice.py']
OLD_LISTS = {REL: ['ztlearn/__init__.py', 'ztlearn/dl/models/trainer.py', 'ztlearn/utils/time_deco_utils.py'], F15: ['ztlearn/dl/models/trainer.py']}
# the names this task needs in each list; the most that the two tasks together may put there
NEEDED = {REL: REFAC011_LIB, F15: ['ztlearn/dl/models/gpt.py'], F17S: REFAC011_LIB}
ALLOWED_EXTRA = {REL: FEAT016_LIB, F15: FEAT016_LIB[:4], F17S: FEAT016_LIB}


def sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def list_in(text):
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', '') == 'LATER_CHANGES' for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError('no LATER_CHANGES list')


def ops(path, text = None):
    old  = STORED[path]['lines']
    new  = (common.read(path) if text is None else text).split('\n')
    return new, [o for o in difflib.SequenceMatcher(None, old, [sha(l) for l in new], autojunk = False).get_opcodes() if o[0] != 'equal']


def problems(path, text = None):
    """ messages about every difference from 6b19be5 that is not approved (empty when only approved lines differ) """
    new, found = ops(path, text)
    text       = '\n'.join(new)
    out        = []
    if path in (REL, F15):
        for tag, i1, i2, j1, j2 in found:
            lines = new[j1:j2]
            if tag == 'insert' and all(l.startswith('#') for l in lines):
                continue
            if tag == 'replace' and i2 - i1 == 1 and len(lines) == 1 and lines[0].startswith('LATER_CHANGES = ['):
                continue
            if tag == 'replace' and all(l.startswith('#') or l.startswith('LATER_CHANGES = [') for l in lines):
                continue            # comment lines inserted next to the replaced list line
            out.append('not approved: {} {}'.format(tag, lines[:3]))
        names = list_in(text)
        if names[:len(OLD_LISTS[path])] != OLD_LISTS[path]:
            out.append('the earlier names are not kept first: {}'.format(names))
        out += ['missing name ' + n for n in NEEDED[path] if n not in names]
        out += ['name not approved ' + n for n in names if n not in OLD_LISTS[path] + NEEDED[path] + ALLOWED_EXTRA[path]]
    elif path == F17S:
        for tag, i1, i2, j1, j2 in found:
            lines = new[j1:j2]
            if tag == 'insert' and all(not l.strip() or l.startswith('#') or l.startswith('LATER_CHANGES = [') or l.startswith('def current_files') for l in lines):
                continue
            if tag == 'replace' and i2 - i1 == 1 and len(lines) == 1 and sha(lines[0].replace(' and p not in LATER_CHANGES', '', 1)) == STORED[path]['lines'][i1]:
                continue
            out.append('not approved: {} {}'.format(tag, lines[:3]))
        names = list_in(text)
        out += ['missing name ' + n for n in NEEDED[path] if n not in names]
        out += ['name not approved ' + n for n in names if n not in NEEDED[path] + ALLOWED_EXTRA[path]]
    else:
        # FEAT-017 test_changed_tests.py: at most 8 changed lines, all replaced or inserted, the functions unchanged
        if sum(max(i2 - i1, j2 - j1) for _, i1, i2, j1, j2 in found) > 12 or any(t == 'delete' for t, *_ in found):
            out.append('more than the approved lines differ')
        if 'ztlearn/dl/models/gpt.py' in text.split('def test_ac09_rel001_the_pin_still_fails_when_another_pinned_file_changes')[0].split('@pytest.mark.parametrize')[-1]:
            out.append('gpt.py is still in the list of files that must make the relaxed pin fail')
    return out


@pytest.mark.parametrize('path', [REL, F15, F17S, F17C])
def test_ac07_the_stored_data_is_that_of_6b19be5(path):
    """AC-07 (data): the stored record has a 64-hex digest, more than 50 line digests and the top-level function names."""
    rec = STORED[path]
    assert len(rec['sha256']) == 64 and len(rec['lines']) > 50 and rec['functions']


def test_ac07_the_checker_accepts_the_approved_change_and_rejects_others():
    """AC-07 (control of the checker): an extra changed line, a removed list, a changed other line and an unapproved name are reported."""
    real = common.read(REL)
    assert problems(REL, real) == []
    assert problems(REL, real.replace('def current_files', '# x\ndef current_files', 1)) == []     # a comment line is tolerated
    assert problems(REL, real.replace('assert changed == []', 'assert True', 1))
    assert problems(REL, real.replace("'ztlearn/dl/models/choice.py', ", '', 1))
    assert problems(REL, real.replace("'ztlearn/utils/tokenizer.py']", "'ztlearn/utils/tokenizer.py', 'ztlearn/backend/numpy_backend.py']", 1))


@pytest.mark.parametrize('path', [REL, F15, F17S, F17C])
def test_ac07_only_the_approved_lines_differ_from_6b19be5(path):
    """AC-07: against the per-line digests of 6b19be5 the file differs (it was changed) by approved lines only, and the top-level function names are
    unchanged."""
    assert sha(common.read(path)) != STORED[path]['sha256'], 'the file is unchanged'
    assert problems(path) == []
    assert [n.name for n in ast.parse(common.read(path)).body if isinstance(n, ast.FunctionDef)] == STORED[path]['functions']


@pytest.mark.parametrize('path', [REL, F15, F17S])
def test_ac07_the_lists_hold_the_names_of_this_task(path):
    """AC-07: LATER_CHANGES is a literal list that holds the names of this task (gpt.py; choice.py where the file pins it) and the comment above it
    says that an approved later task adds names."""
    assert all(n in list_in(common.read(path)) for n in NEEDED[path])
    text = common.read(path)
    comment = ' '.join(l for l in text[:text.index('LATER_CHANGES = [')].split('\n')[-5:] if l.startswith('#')).lower()
    assert 'approv' in comment and ('later task' in comment or 'later' in comment), comment


def test_ac07_feat017_changed_tests_follow_the_lists():
    """AC-07: the APPROVED lists of FEAT-017 test_changed_tests.py equal the lists of the two files (so that its own checks still hold) and the copies
    that must keep failing no longer use gpt.py."""
    text = common.read(F17C)
    ns   = {}
    block = text[text.index('APPROVED = '):text.index('# the replaced line')]
    exec('REL = {!r}\nF15 = {!r}\n'.format(REL, F15) + '\n'.join(l for l in block.split('\n') if not l.startswith('#')), ns)
    assert ns['APPROVED'][REL] == list_in(common.read(REL)) and ns['APPROVED'][F15] == list_in(common.read(F15))
    assert "'ztlearn/dl/models/gpt.py', 'ztlearn/utils/__init__.py'" not in text and "append(root, 'ztlearn/dl/models/gpt.py')" not in text


# ------------------------------------------------------------------ the relaxed pins on a temporary copy

def make_copy(tmp_path, suite, library_files, extra_dirs = ()):
    root = str(tmp_path / 'copy')
    shutil.copytree(os.path.join(common.ROOT, 'tests', 'acceptance', suite), os.path.join(root, 'tests', 'acceptance', suite), ignore = shutil.ignore_patterns('__pycache__'))
    shutil.copy(os.path.join(common.ROOT, 'pytest.ini'), os.path.join(root, 'pytest.ini'))
    for rel in library_files:
        os.makedirs(os.path.dirname(os.path.join(root, rel)), exist_ok = True)
        shutil.copy(os.path.join(common.ROOT, rel), os.path.join(root, rel))
    return root


def tree_files(*tops):
    out = []
    for top in tops:
        for base, dirs, names in os.walk(os.path.join(common.ROOT, top)):
            dirs[:] = [d for d in dirs if d != '__pycache__']
            out += [os.path.relpath(os.path.join(base, n), common.ROOT) for n in names if n.endswith('.py')]
    return out


def append(root, rel):
    with open(os.path.join(root, rel), 'a') as f:
        f.write('\n# changed in the copy\n')


def pytest_in(root, target):
    env = {k: v for k, v in os.environ.items() if k not in ('ZTLEARN_BACKEND', 'ZTLEARN_DIFF')}
    env['PYTHONPATH'] = root
    proc = subprocess.run([sys.executable, '-m', 'pytest', target, '-q', '-p', 'no:cacheprovider', '-c', os.path.join(root, 'pytest.ini'), '--rootdir', root,
                           '--import-mode=importlib'], cwd = root, env = env, capture_output = True, text = True, timeout = 900)
    return proc.returncode, (proc.stdout.strip().splitlines() or [''])[-1], proc.stdout[-1500:]


PINS = {
    REL : ('REL-001',  'test_ac05_every_library_file_except_the_version_module_has_its_sha256_of_103e62e', None),
    F15 : ('FEAT-015', 'test_ac10_the_listed_files_are_byte_identical_to_5182212', None),
    F17S: ('FEAT-017', 'test_ac08_every_file_outside_section_7_has_its_digest_of_ca25cee', None),
}


def pin_files(path):
    if path == REL:
        import json
        with open(os.path.join(common.ROOT, 'tests', 'acceptance', 'REL-001', 'files_103e62e.json')) as f:
            return [p for p in json.load(f) if p != '__version_lines__']
    if path == F17S:
        import json
        with open(os.path.join(common.ROOT, 'tests', 'acceptance', 'FEAT-017', 'files_ca25cee.json')) as f:
            return list(json.load(f))
    return tree_files('ztlearn')


@pytest.mark.parametrize('path', [REL, F15, F17S])
@pytest.mark.parametrize('allowed', REFAC011_LIB)
def test_ac07_the_pin_passes_when_an_allowed_file_changes(tmp_path, path, allowed):
    """AC-07: on a copy of the library, the relaxed digest test passes as it is and still passes with a line appended to gpt.py or choice.py (the F15
    pin does not list choice.py: it is not one of its files, so the change is invisible to it)."""
    suite, test, _ = PINS[path]
    root = make_copy(tmp_path, suite, pin_files(path))
    code, last, out = pytest_in(root, '{}::{}'.format(os.path.join('tests', 'acceptance', suite, os.path.basename(path)), test))
    assert code == 0 and ' passed' in last and 'failed' not in last, out
    append(root, allowed)
    code, last, out = pytest_in(root, '{}::{}'.format(os.path.join('tests', 'acceptance', suite, os.path.basename(path)), test))
    assert code == 0 and ' passed' in last and 'failed' not in last, out


@pytest.mark.parametrize('path, other', [(REL, 'ztlearn/dl/models/decisions.py'), (REL, 'ztlearn/dl/models/sequential.py'), (REL, 'ztlearn/backend/numpy_backend.py'),
                                         (F15, 'ztlearn/dl/models/decisions.py'), (F15, 'ztlearn/dl/models/sequential.py'),
                                         (F17S, 'ztlearn/dl/models/decisions.py'), (F17S, 'ztlearn/dl/models/sequential.py'), (F17S, 'ztlearn/backend/numpy_backend.py')])
def test_ac07_the_pin_still_fails_when_another_pinned_file_changes(tmp_path, path, other):
    """AC-07: on a copy, a line appended to a file that this task does not change (decisions.py, sequential.py, the numpy backend) makes the digest
    test fail, with the allowed files changed too (the FEAT-015 pin lists no backend file, so the backend is tried on the other two only)."""
    suite, test, _ = PINS[path]
    root = make_copy(tmp_path, suite, pin_files(path))
    for allowed in REFAC011_LIB:
        append(root, allowed)
    append(root, other)
    code, last, out = pytest_in(root, '{}::{}'.format(os.path.join('tests', 'acceptance', suite, os.path.basename(path)), test))
    assert code != 0 and 'failed' in last, out
