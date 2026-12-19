# -*- coding: utf-8 -*-
"""REL-001 AC-05 (FR-05): the library is byte-identical to commit 103e62e except for the tuple in ztlearn/__version__.py.

Stored (gen_stored.py, read from 103e62e with git ls-tree and git show; no git is needed here): the sha256 of every file tracked under ztlearn/
(files_103e62e.json) and the lines of __version__.py. Files of the working tree under ztlearn/ that are not stored are tolerated only when they
are not Python files and lie under ztlearn/datasets/ (downloaded datasets, gitignored); __pycache__ folders and .pyc files are ignored."""

import os
import re

import r1common as common

VERSION_PATH = 'ztlearn/__version__.py'
LINES_KEY    = '__version_lines__'

# Library files that a later task changes on purpose, each with the human's approval at that task's Gate A (the file is re-locked). Every other file
# stays pinned to 103e62e. An approved later task adds its names here (FEAT-017: the log argument of fit and evaluate, the top-level version string).
# REFAC-011 (one token-choice implementation): gpt.py, choice.py. FEAT-016 (padding masks): multihead.py, cross.py, block.py, decoder.py, encoder_decoder.py,
# models/transformer.py, objectives.py (the masked loss), utils/tokenizer.py (seq2seq_pairs). Each of these is approved at that later task's Gate A.
LATER_CHANGES = ['ztlearn/__init__.py', 'ztlearn/dl/models/trainer.py', 'ztlearn/utils/time_deco_utils.py', 'ztlearn/dl/models/gpt.py', 'ztlearn/dl/models/choice.py', 'ztlearn/dl/layers/attention/multihead.py', 'ztlearn/dl/layers/attention/cross.py', 'ztlearn/dl/layers/transformer/block.py', 'ztlearn/dl/layers/transformer/decoder.py', 'ztlearn/dl/layers/transformer/encoder_decoder.py', 'ztlearn/dl/models/transformer.py', 'ztlearn/objectives.py', 'ztlearn/utils/tokenizer.py']


def stored_files():
    data = common.stored('files_103e62e.json')
    lines = data.pop(LINES_KEY)
    return data, lines


def current_files():
    out = {}
    for base, dirs, names in os.walk(os.path.join(common.ROOT, 'ztlearn')):
        dirs[:] = [d for d in dirs if d != '__pycache__']
        for n in names:
            if n.endswith('.pyc'):
                continue
            full = os.path.join(base, n)
            out[os.path.relpath(full, common.ROOT).replace(os.sep, '/')] = full
    return out


def test_ac05_the_stored_digests_are_those_of_103e62e():
    """AC-05 (data): the stored file has a 64-hex sha256 for each of at least 100 files under ztlearn/, including __version__.py, backend/numpy_backend.py and dl/models/transformer.py, and the stored __version__.py has the tuple 2, 0, 0."""
    files, lines = stored_files()
    assert len(files) >= 100 and all(re.match(r'^[0-9a-f]{64}$', v) for v in files.values())
    assert {VERSION_PATH, 'ztlearn/backend/numpy_backend.py', 'ztlearn/dl/models/transformer.py'} <= set(files)
    assert 'VERSION = (2, 0, 0)' in lines


def test_ac05_every_library_file_except_the_version_module_has_its_sha256_of_103e62e():
    """AC-05: every stored file other than ztlearn/__version__.py exists and has the stored sha256."""
    files, _ = stored_files()
    current  = current_files()
    missing  = [p for p in files if p not in current]
    assert missing == []
    changed  = [p for p in files if p != VERSION_PATH and p not in LATER_CHANGES and common.sha(open(current[p], 'rb').read()) != files[p]]
    assert changed == []


def test_ac05_no_file_was_added_under_the_library():
    """AC-05: no file under ztlearn/ exists that was not there at 103e62e, except non-Python files under ztlearn/datasets/ (downloaded data)."""
    files, _ = stored_files()
    extra = [p for p in current_files() if p not in files and not (p.startswith('ztlearn/datasets/') and not p.endswith('.py'))]
    assert extra == []


def test_ac05_the_version_module_differs_from_103e62e_only_in_the_tuple_line():
    """AC-05: ztlearn/__version__.py has the same number of lines as at 103e62e, differs in exactly one line, and that line is `VERSION = (a, b, c)` with three integers, the tuple of the release (not (2, 0, 0))."""
    _, old = stored_files()
    new = common.read(VERSION_PATH).split('\n')
    assert len(new) == len(old)
    diff = [(o, n) for o, n in zip(old, new) if o != n]
    assert len(diff) == 1, diff
    assert diff[0][0] == 'VERSION = (2, 0, 0)'
    assert re.match(r'^VERSION = \(\d+, \d+, \d+\)$', diff[0][1]), diff
    assert diff[0][1] != 'VERSION = (2, 0, 0)'


def test_ac05_the_comparison_distinguishes_a_changed_file():
    """AC-05 (control of the comparison): a changed byte gives another sha256."""
    assert common.sha(b'a = 1\n') != common.sha(b'a = 2\n')
