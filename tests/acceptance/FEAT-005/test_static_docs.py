# -*- coding: utf-8 -*-
"""FEAT-005 AC-14: docs, docstrings, unchanged backend / autodiff / differentiation, unchanged __all__ lists, only Dense changed in
core.py, import and in-place rules for the new package and core.py. Stored values are those of commit 699b9b8 (gen_stored.py)."""

import ast
import glob
import hashlib
import importlib
import inspect
import json
import os
import re

import pytest

import f5common as common

ROOT = common.ROOT
PACKAGE = os.path.join(ROOT, 'ztlearn', 'dl', 'layers', 'attention')
CORE    = 'ztlearn/dl/layers/core.py'


def stored(name):
    with open(os.path.join(common.HERE, name)) as f:
        return json.load(f)


def read(path):
    with open(path if os.path.isabs(path) else os.path.join(ROOT, path), encoding = 'utf-8') as f:
        return f.read()


def whole_word(name):
    return re.compile(r'(?<![A-Za-z0-9_])' + name + r'(?![A-Za-z0-9_])')


# ------------------------------------------------------------------ docs and docstrings

def docs():
    parts = {}
    for path in sorted(glob.glob(os.path.join(ROOT, 'docs', 'source', '**', '*.rst'), recursive = True)):
        parts[os.path.relpath(path, ROOT)] = read(path)
    return parts


@pytest.mark.parametrize('name', ['Attention', 'MultiHeadAttention'])
def test_ac14_the_docs_name_each_class_in_prose(name):
    """AC-14 / FR-09: the .rst files under docs/source/ name Attention and MultiHeadAttention as whole words (the longer name does not count for the shorter)."""
    assert any(whole_word(name).search(t) for t in docs().values()), name + ' is not named in docs/source/'


def test_ac14_the_docs_describe_the_causal_mask_and_the_sublayers():
    """AC-14 / FR-09: some .rst text names the layers and, within 3000 characters of them, the words 'causal' and 'query' (case-insensitive)."""
    found = False
    for text in docs().values():
        for m in whole_word('MultiHeadAttention').finditer(text):
            window = text[max(0, m.start() - 3000): m.end() + 3000].lower()
            found = found or ('causal' in window and 'query' in window)
    assert found


def test_ac14_the_docs_include_a_page_for_the_new_package_that_is_in_a_toctree():
    """AC-14 / FR-09: some .rst file under docs/source/ documents the package ztlearn.dl.layers.attention (an automodule directive for it or one of its modules), and its name is listed in a toctree of another .rst file."""
    pages = {p: t for p, t in docs().items() if re.search(r'automodule::\s+ztlearn\.dl\.layers\.attention', t)}
    assert pages, 'no page documents ztlearn.dl.layers.attention'
    stems = {os.path.basename(p)[:-4] for p in pages}
    others = [t for p, t in docs().items() if p not in pages]
    listed = any(re.search(r'^\s+' + re.escape(s) + r'\s*$', t, re.M) for s in stems for t in others)
    assert listed, 'the page for the attention package is in no toctree'


@pytest.mark.parametrize('name', ['Attention', 'MultiHeadAttention'])
def test_ac14_each_class_has_a_docstring_with_a_reference_line_and_a_url(name):
    """AC-14 / FR-09: the docstring of each class is more than a line, has a reference section and a line with a URL (http:// or https://)."""
    from ztlearn.dl import layers
    doc = inspect.getdoc(getattr(layers, name)) or ''
    assert len(doc) > 200, name
    assert 'reference' in doc.lower()
    assert any(re.search(r'https?://\S+', line) for line in doc.splitlines())


# ------------------------------------------------------------------ backend, autodiff, differentiation unchanged

def test_ac14_no_file_under_backend_autodiff_or_differentiation_differs_from_699b9b8():
    """AC-14 / FR-10: every file under ztlearn/backend/, ztlearn/autodiff/ and ztlearn/differentiation/ has the sha256 stored from 699b9b8, and there is no other file (bytecode caches left out)."""
    digests = stored('tree_digests_699b9b8.json')
    current = {}
    for folder in ('backend', 'autodiff', 'differentiation'):
        for base, dirs, names in os.walk(os.path.join(ROOT, 'ztlearn', folder)):
            dirs[:] = [d for d in dirs if d != '__pycache__']
            for n in names:
                if n.endswith('.pyc'):
                    continue
                path = os.path.join(base, n)
                with open(path, 'rb') as f:
                    current[os.path.relpath(path, ROOT).replace(os.sep, '/')] = hashlib.sha256(f.read()).hexdigest()
    assert len(digests) >= 10
    assert sorted(current) == sorted(digests), sorted(set(current) ^ set(digests))
    assert not [p for p in digests if current[p] != digests[p]]


def test_ac14_the_stored_all_lists_are_the_same_set_for_both_backends():
    """AC-14 (data): the stored __all__ lists (taken at 699b9b8) have 119 unique names for each backend, the same set."""
    lists = stored('backend_all_699b9b8.json')
    assert len(lists['numpy']) == len(lists['torch']) == len(set(lists['numpy'])) == 119
    assert sorted(lists['numpy']) == sorted(lists['torch'])


@pytest.mark.parametrize('name', ['numpy', 'torch'])
def test_ac14_backend_all_lists_equal_the_stored_lists(name):
    """AC-14 / section 3: the __all__ list of each backend equals the list stored at 699b9b8 exactly (same names, same order): no backend function is added."""
    common.need(name)
    module = importlib.import_module('ztlearn.backend.{}_backend'.format(name))
    assert list(module.__all__) == stored('backend_all_699b9b8.json')[name]


# ------------------------------------------------------------------ only Dense changed in core.py

def segments(text):
    out = {}
    for index, node in enumerate(ast.parse(text).body):
        if isinstance(node, ast.ClassDef) and node.name == 'Dense':
            continue
        key = 'ClassDef:' + node.name if isinstance(node, (ast.ClassDef, ast.FunctionDef)) else '{}:{}'.format(type(node).__name__, index)
        out[key] = hashlib.sha256(ast.get_source_segment(text, node).encode('utf-8')).hexdigest()
    return out


def test_ac14_core_py_has_the_same_statements_as_at_699b9b8_except_dense():
    """AC-14 / section 6: every class of ztlearn/dl/layers/core.py other than Dense, and every import line, has the source text it had at 699b9b8, and no class or function was added there."""
    want = stored('core_segments_699b9b8.json')
    now  = segments(read(CORE))
    for key, digest in want.items():
        if key.startswith('ClassDef:'):
            assert now.get(key) == digest, key + ' changed'
        else:
            assert digest in now.values(), key + ' changed'
    assert sorted(k for k in now if k.startswith(('ClassDef:', 'FunctionDef:'))) == sorted(k for k in want if k.startswith('ClassDef:'))


# ------------------------------------------------------------------ import and in-place rules

def rule_problems(tree):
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


FORBIDDEN_WORDS = ['get_backend', 'set_backend', 'get_differentiation', 'set_differentiation', 'get_auto_engine', 'autodiff', 'ZTLEARN_BACKEND', 'ZTLEARN_DIFF']


def package_files():
    return sorted(glob.glob(os.path.join(PACKAGE, '*.py')))


def test_ac14_the_rule_scanner_detects_what_it_looks_for():
    """Guard: the scanner flags numpy / torch imports in every form, augmented and subscript assignments and out= arguments, and accepts plain code."""
    bad = ast.parse('import numpy as np\nfrom torch import nn\nimportlib.import_module("numpy")\nx += 1\ny[0] = 2\nz[1] += 3\nf(a, out = b)\n')
    assert len(rule_problems(bad)) == 7
    assert rule_problems(ast.parse('from ztlearn import backend as B\nx = B.exp(y) * 2\nself.a = 1\n')) == []


def test_ac14_the_package_has_an_init_and_one_module_per_class():
    """AC-14 / FR-08: ztlearn/dl/layers/attention/ has __init__.py and at least two other modules, and each class is defined in a file of its own."""
    names = [os.path.basename(p) for p in package_files()]
    assert '__init__.py' in names and len(names) >= 3, names
    defining = {}
    for path in package_files():
        for node in ast.parse(read(path)).body:
            if isinstance(node, ast.ClassDef) and node.name in ('Attention', 'MultiHeadAttention'):
                defining[node.name] = path
    assert sorted(defining) == ['Attention', 'MultiHeadAttention'] and len(set(defining.values())) == 2


def test_ac14_no_numpy_or_torch_import_and_no_in_place_write_in_the_package_or_core():
    """AC-14: the files of the new package and ztlearn/dl/layers/core.py import neither numpy nor torch and contain no in-place write (no augmented assignment, no subscript assignment, no out=)."""
    assert package_files()
    for path in package_files() + [os.path.join(ROOT, CORE)]:
        assert rule_problems(ast.parse(read(path))) == [], path


def test_ac14_the_package_and_core_do_not_ask_about_the_backend_or_the_mode():
    """AC-14: none of the new files and core.py contains get_backend, set_backend, get_differentiation, set_differentiation, get_auto_engine, autodiff, ZTLEARN_BACKEND or ZTLEARN_DIFF."""
    assert package_files()
    for path in package_files() + [os.path.join(ROOT, CORE)]:
        text = read(path)
        for word in FORBIDDEN_WORDS:
            assert word not in text, '{} contains {}'.format(path, word)


def test_ac14_the_package_holds_no_parameter_of_its_own():
    """AC-14 / section 6: the new package never calls add_parameter (all weights are in Dense sublayers) and does build its sublayers with build_sublayer."""
    text = '\n'.join(read(p) for p in package_files())
    assert 'add_parameter' not in text
    assert 'build_sublayer' in text
