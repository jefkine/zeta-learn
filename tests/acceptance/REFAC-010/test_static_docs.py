# -*- coding: utf-8 -*-
"""REFAC-010 AC-12 (static checks) and AC-14 (documentation)."""

import ast
import glob
import json
import os
import re

import pytest

import r10common as common

ROOT = common.ROOT


def sources(pattern):
    return sorted(glob.glob(os.path.join(ROOT, pattern)))


def stored_lists():
    with open(os.path.join(common.HERE, 'backend_all_e2a2e47.json')) as f:
        return json.load(f)


def test_ac12_stored_lists_have_the_112_names_each():
    """AC-12 (data): the stored copy of the two __all__ lists (taken at e2a2e47) has 112 names each, the same set."""
    lists = stored_lists()
    assert len(lists['numpy']) == 112 and len(lists['torch']) == 112
    assert sorted(lists['numpy']) == sorted(lists['torch'])


@pytest.mark.parametrize('name', ['numpy', 'torch'])
def test_ac12_backend_all_lists_are_unchanged(name):
    """AC-12: the __all__ list of each backend module, with the names that are not in the stored copy removed, is the stored copy
    (same names, same order). Names may be added; none may be removed, renamed or moved (changed by FEAT-002, section 7)."""
    import importlib
    module = importlib.import_module('ztlearn.backend.{}_backend'.format(name))
    stored = stored_lists()[name]
    assert [n for n in module.__all__ if n in set(stored)] == stored


FILES = sources('ztlearn/dl/layers/recurrent/*.py') + [os.path.join(ROOT, 'ztlearn', 'activations.py')]


def test_ac12_the_files_to_check_exist():
    """AC-12 (control): the three layer files and activations.py are among the files checked."""
    names = {os.path.basename(f) for f in FILES}
    assert {'rnn.py', 'gru.py', 'lstm.py', 'activations.py'} <= names


@pytest.mark.parametrize('path', FILES, ids = [os.path.relpath(f, ROOT) for f in FILES])
def test_ac12_no_numpy_import_and_no_backend_branching(path):
    """AC-12: no numpy import and no get_backend / get_differentiation call in the recurrent layers or in activations.py."""
    with open(path) as f:
        tree = ast.parse(f.read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split('.')[0] != 'numpy', 'import {} at line {}'.format(alias.name, node.lineno)
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or '').split('.')[0] != 'numpy', 'from {} import at line {}'.format(node.module, node.lineno)
        elif isinstance(node, ast.Attribute):
            assert node.attr not in ('get_backend', 'get_differentiation'), '{} at line {}'.format(node.attr, node.lineno)
        elif isinstance(node, ast.Name):
            assert node.id not in ('get_backend', 'get_differentiation'), '{} at line {}'.format(node.id, node.lineno)


DOCS = {'RNN': ['h_t'], 'GRU': ['h_t', 'u_t', 'r_t', 'update', 'reset'], 'LSTM': ['h_t', 'f_t', 'i_t', 'o_t', 'forget']}


@pytest.mark.parametrize('name', ['RNN', 'GRU', 'LSTM'])
def test_ac12_class_docstring_keeps_the_equations(name):
    """AC-12: each of the three layer classes still has a docstring that mentions h_t or the gate names."""
    import inspect
    from ztlearn.dl import layers
    doc = inspect.getdoc(getattr(layers, name)) or ''
    assert any(token in doc for token in DOCS[name]), doc
    assert len(doc) > 100


# ------------------------------------------------------------------ AC-14

def toctree_pages():
    """ the .rst pages named in the toctrees of docs/index.rst (paths relative to docs/) """
    with open(os.path.join(ROOT, 'docs', 'index.rst')) as f:
        lines = f.read().splitlines()
    pages, in_tree = [], False
    for line in lines:
        if line.strip().startswith('.. toctree::'):
            in_tree = True
            continue
        if in_tree:
            if line.strip() == '' or line.strip().startswith(':'):
                continue
            if not line.startswith(' '):
                in_tree = False
                continue
            name = line.strip().split('<')[-1].rstrip('>').strip()
            pages.append(os.path.join(ROOT, 'docs', name + '.rst'))
    return pages


def test_ac14_the_backend_page_is_linked_from_the_index():
    """AC-14 (control): docs/source/backend.rst exists and is linked from docs/index.rst."""
    assert os.path.join(ROOT, 'docs', 'source', 'backend.rst') in toctree_pages()


def test_ac14_a_linked_page_mentions_the_thread_count_and_omp_num_threads():
    """AC-14: the backend page, or a page linked from the index, mentions OMP_NUM_THREADS and threads."""
    candidates = [os.path.join(ROOT, 'docs', 'source', 'backend.rst')] + toctree_pages()
    found = []
    for path in candidates:
        if os.path.exists(path):
            with open(path) as f:
                text = f.read()
            if 'OMP_NUM_THREADS' in text and re.search(r'threads?\b', text, re.I):
                found.append(path)
    assert found, 'no page of {} mentions OMP_NUM_THREADS and threads'.format([os.path.relpath(c, ROOT) for c in candidates])
