# -*- coding: utf-8 -*-
"""FEAT-006 AC-14: docs, docstrings, no file under ztlearn/ that existed at 69cd74e differs from it (stored digests) except the export list
ztlearn/dl/layers/__init__.py, which has inserted lines only, both backend __all__ lists unchanged, the new package imports neither numpy
nor torch, has no in-place write and does not ask about the backend or the mode. Stored values are those of commit 69cd74e (gen_stored.py)."""

import ast
import difflib
import glob
import hashlib
import importlib
import inspect
import json
import os
import re
import sys

import pytest

import f6common as common

ROOT    = common.ROOT
PACKAGE = os.path.join(ROOT, 'ztlearn', 'dl', 'layers', 'transformer')
PACKAGE_REL = 'ztlearn/dl/layers/transformer/'
LAYERS_INIT = 'ztlearn/dl/layers/__init__.py'


def stored(name):
    with open(os.path.join(common.HERE, name)) as f:
        return json.load(f)


def read(path):
    with open(path if os.path.isabs(path) else os.path.join(ROOT, path), encoding = 'utf-8') as f:
        return f.read()


def whole_word(name):
    return re.compile(r'(?<![A-Za-z0-9_])' + name + r'(?![A-Za-z0-9_])')


def sha(data):
    return hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------------ docs and docstrings

def docs():
    parts = {}
    for path in sorted(glob.glob(os.path.join(ROOT, 'docs', 'source', '**', '*.rst'), recursive = True)):
        parts[os.path.relpath(path, ROOT)] = read(path)
    return parts


@pytest.mark.parametrize('name', common.NEW_CLASSES)
def test_ac14_the_docs_name_each_class_in_prose(name):
    """AC-14 / FR-09: the .rst files under docs/source/ name each of the four classes as a whole word."""
    assert any(whole_word(name).search(t) for t in docs().values()), name + ' is not named in docs/source/'


def test_ac14_the_docs_include_a_page_for_the_new_package_that_is_in_a_toctree():
    """AC-14 / FR-09: some .rst file under docs/source/ documents the package ztlearn.dl.layers.transformer (an automodule directive for it or one of its modules), and its name is listed in a toctree of another .rst file."""
    pages = {p: t for p, t in docs().items() if re.search(r'automodule::\s+ztlearn\.dl\.layers\.transformer', t)}
    assert pages, 'no page documents ztlearn.dl.layers.transformer'
    stems  = {os.path.basename(p)[:-4] for p in pages}
    others = [t for p, t in docs().items() if p not in pages]
    listed = any(re.search(r'^\s+' + re.escape(s) + r'\s*$', t, re.M) for s in stems for t in others)
    assert listed, 'the page for the transformer package is in no toctree'


@pytest.mark.parametrize('name', common.NEW_CLASSES)
def test_ac14_each_class_has_a_docstring_with_a_reference_line_and_a_url(name):
    """AC-14 / FR-09: the docstring of each class is more than a line, has a reference section and a line with a URL (http:// or https://)."""
    from ztlearn.dl import layers
    doc = inspect.getdoc(getattr(layers, name)) or ''
    assert len(doc) > 200, name
    assert 'reference' in doc.lower()
    assert any(re.search(r'https?://\S+', line) for line in doc.splitlines())


# ------------------------------------------------------------------ the library outside the new package is unchanged

def line_diff(old_digests, new_text):
    """ (problems, inserted lines): a problem is a deleted or altered line """
    new_lines   = new_text.split('\n')
    new_digests = [sha(l.encode('utf-8')) for l in new_lines]
    problems, added = [], []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old_digests, new_digests, autojunk = False).get_opcodes():
        if tag == 'equal':
            continue
        if tag == 'insert':
            added += new_lines[j1:j2]
            continue
        problems.append((tag, i1 + 1, i2, new_lines[j1:min(j2, j1 + 3)]))
    return problems, added


def current_library_files():
    out = {}
    for base, dirs, names in os.walk(os.path.join(ROOT, 'ztlearn')):
        dirs[:] = [d for d in dirs if d != '__pycache__']
        for n in names:
            if n.endswith('.pyc'):
                continue
            out[os.path.relpath(os.path.join(base, n), ROOT).replace(os.sep, '/')] = os.path.join(base, n)
    return out


def test_ac14_the_stored_tree_digests_cover_the_library():
    """AC-14 (data): the stored digests (taken at 69cd74e) cover at least 80 files under ztlearn/ including layers/__init__.py and core.py."""
    digests = stored('tree_digests_69cd74e.json')
    assert len(digests) >= 80 and LAYERS_INIT in digests and 'ztlearn/dl/layers/core.py' in digests
    assert len(stored('layers_init_69cd74e.json')) > 30


def test_ac14_no_file_that_existed_at_69cd74e_differs_from_it_except_the_layers_export_list():
    """AC-14 / FR-10: every file under ztlearn/ that existed at 69cd74e still exists with the stored sha256, except ztlearn/dl/layers/__init__.py (checked line by line below)."""
    digests, current = stored('tree_digests_69cd74e.json'), current_library_files()
    missing = [p for p in digests if p not in current]
    assert not missing, missing
    changed = []
    for path, digest in digests.items():
        if path == LAYERS_INIT:
            continue
        with open(current[path], 'rb') as f:
            if sha(f.read()) != digest:
                changed.append(path)
    assert not changed, changed


def test_ac14_the_only_new_python_files_are_in_the_new_package():
    """AC-14 / section 6: every .py file under ztlearn/ that did not exist at 69cd74e is in ztlearn/dl/layers/transformer/."""
    digests = stored('tree_digests_69cd74e.json')
    new = [p for p in current_library_files() if p.endswith('.py') and p not in digests]
    assert new, 'the new package has no file'
    assert all(p.startswith(PACKAGE_REL) for p in new), [p for p in new if not p.startswith(PACKAGE_REL)]


def test_ac14_the_layers_export_list_has_inserted_lines_only_and_exports_the_four_classes():
    """AC-14 / FR-10: ztlearn/dl/layers/__init__.py differs from 69cd74e by inserted lines only (per-line digests), and the inserted lines name the four classes."""
    problems, added = line_diff(stored('layers_init_69cd74e.json'), read(LAYERS_INIT))
    assert problems == []
    assert added
    for name in common.NEW_CLASSES:
        assert any(whole_word(name).search(l) for l in added), name


def test_ac14_the_line_diff_checker_accepts_insertions_and_rejects_the_rest():
    """AC-14 (control of the checker): added lines pass; a deleted line, an altered line and a replaced line fail."""
    old = [sha(l.encode('utf-8')) for l in ['a = 1', 'def f():', '    return 2', '']]
    assert line_diff(old, '\n'.join(['a = 1', '# new', 'def f():', '    return 2', '']))[0] == []
    for lines in (['a = 1', 'def f():', ''], ['a = 1', 'def f():', '    return 3', ''], ['b = 1', 'def f():', '    return 2', '']):
        assert line_diff(old, '\n'.join(lines))[0]


def test_ac14_the_stored_all_lists_are_the_same_set_for_both_backends():
    """AC-14 (data): the stored __all__ lists (taken at 69cd74e) have 119 unique names for each backend, the same set."""
    lists = stored('backend_all_69cd74e.json')
    assert len(lists['numpy']) == len(lists['torch']) == len(set(lists['numpy'])) == 119
    assert sorted(lists['numpy']) == sorted(lists['torch'])


@pytest.mark.parametrize('name', ['numpy', 'torch'])
def test_ac14_backend_all_lists_equal_the_stored_lists(name):
    """AC-14 / section 3: the __all__ list of each backend equals the list stored at 69cd74e exactly (same names, same order): no backend function is added."""
    common.need(name)
    module = importlib.import_module('ztlearn.backend.{}_backend'.format(name))
    assert list(module.__all__) == stored('backend_all_69cd74e.json')[name]


# ------------------------------------------------------------------ import and in-place rules for the new package

FORBIDDEN_METHODS = {'sum', 'mean', 'reshape', 'astype', 'copy', 'transpose', 'dot', 'flatten', 'ravel', 'squeeze', 'fill', 'argmax', 'max',
                     'min', 'var', 'std', 'clip', 'repeat', 'tolist'}
FORBIDDEN_WORDS   = ['get_backend', 'set_backend', 'get_differentiation', 'set_differentiation', 'get_auto_engine', 'autodiff',
                     'ZTLEARN_BACKEND', 'ZTLEARN_DIFF']
LITERALS          = (ast.List, ast.Dict, ast.Set, ast.Tuple)


def rule_problems(tree):
    """ imports of numpy / torch, in-place writes, out= arguments, the attribute .T and array-method calls on anything but B or a literal """
    stdlib   = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            stdlib |= {(a.asname or a.name).split('.')[0] for a in node.names if a.name.split('.')[0] in sys.stdlib_module_names}
    problems = []
    for node in ast.walk(tree):
        modules = []
        if isinstance(node, ast.Import):
            modules = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            modules = [node.module or '']
        elif isinstance(node, ast.Call):
            f      = node.func
            called = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
            if called in ('__import__', 'import_module') and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                modules = [node.args[0].value]
            problems += [('out= argument', node.lineno) for k in node.keywords if k.arg == 'out']
            if isinstance(f, ast.Attribute) and f.attr in FORBIDDEN_METHODS:
                owner = f.value
                if not ((isinstance(owner, ast.Name) and (owner.id == 'B' or owner.id in stdlib)) or isinstance(owner, LITERALS)):
                    problems.append(('method .{}()'.format(f.attr), node.lineno))
        elif isinstance(node, ast.Attribute) and node.attr == 'T':
            problems.append(('attribute .T', node.lineno))
        for m in modules:
            if m.split('.')[0] in ('numpy', 'torch'):
                problems.append(('import ' + m, node.lineno))
        if isinstance(node, ast.AugAssign):
            problems.append(('augmented assignment', node.lineno))
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        for t in targets:
            for sub in ast.walk(t):
                if isinstance(sub, ast.Subscript):
                    problems.append(('subscript assignment', node.lineno))
    return problems


def package_files():
    return sorted(glob.glob(os.path.join(PACKAGE, '*.py')))


def test_ac14_the_rule_scanner_detects_what_it_looks_for():
    """Guard: the scanner flags numpy / torch imports in every form, augmented and subscript assignments, out= arguments, .T and array-method calls, and accepts plain code."""
    bad = ast.parse('import numpy as np\nfrom torch import nn\nimportlib.import_module("numpy")\nx += 1\ny[0] = 2\nz[1] += 3\nf(a, out = b)\na.T\na.sum()\nself.w.value.copy()\n')
    assert len(rule_problems(bad)) == 10
    assert rule_problems(ast.parse('import math\nfrom ztlearn import backend as B\nx = B.exp(y) * 2\nself.a = 1\nB.sum(a)\n[1, 2].copy()\nmath.fsum(a)\n')) == []


def test_ac14_the_package_has_an_init_and_defines_the_four_classes():
    """AC-14 / FR-08: ztlearn/dl/layers/transformer/ has __init__.py and at least one other module, and the four classes are defined in its files."""
    names = [os.path.basename(p) for p in package_files()]
    assert '__init__.py' in names and len(names) >= 2, names
    defined = set()
    for path in package_files():
        defined |= {n.name for n in ast.parse(read(path)).body if isinstance(n, ast.ClassDef)}
    assert set(common.NEW_CLASSES) <= defined


def test_ac14_no_numpy_or_torch_import_no_in_place_write_no_transposed_attribute_no_array_method_in_the_package():
    """AC-14 / section 6: the files of the new package import neither numpy nor torch and contain no in-place write (no augmented assignment, no subscript assignment, no out=), no .T attribute and no array-method call outside B (the rules of the earlier locked suites)."""
    assert package_files()
    for path in package_files():
        assert rule_problems(ast.parse(read(path))) == [], path


def test_ac14_the_package_does_not_ask_about_the_backend_or_the_mode():
    """AC-14: none of the package files contains get_backend, set_backend, get_differentiation, set_differentiation, get_auto_engine, autodiff, ZTLEARN_BACKEND or ZTLEARN_DIFF."""
    assert package_files()
    for path in package_files():
        text = read(path)
        for word in FORBIDDEN_WORDS:
            assert word not in text, '{} contains {}'.format(path, word)


def class_nodes():
    out = {}
    for path in package_files():
        for node in ast.parse(read(path)).body:
            if isinstance(node, ast.ClassDef):
                out[node.name] = node
    return out


def calls_in(node):
    found = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            f = sub.func
            found.add(f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None)
    return found


def test_ac14_the_composites_hold_no_parameter_of_their_own_and_the_embedding_does():
    """AC-14 / section 6: the class bodies of FeedForward and TransformerBlock never call add_parameter and do call build_sublayer; PositionalEmbedding calls add_parameter."""
    classes = class_nodes()
    for name in ('FeedForward', 'TransformerBlock'):
        calls = calls_in(classes[name])
        assert 'add_parameter' not in calls and 'build_sublayer' in calls, name
    assert 'add_parameter' in calls_in(classes['PositionalEmbedding'])
    assert 'add_parameter' not in calls_in(classes['PositionalEncoding'])
