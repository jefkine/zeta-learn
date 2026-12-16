# -*- coding: utf-8 -*-
"""FEAT-009 AC-11: static rules for mixture.py and block.py (no numpy or torch import, no in-place write, no array-method call, no question about
the backend or the mode, no autodiff import), the two __init__.py files differ from commit 5acfb2a by inserted lines only, both backend __all__
lists are unchanged, the docs under docs/source/ name MixtureOfExperts, top_k, gate_weights and feed_forward, and the class docstring says that
every expert is computed for every position and cites a reference. Stored values are those of commit 5acfb2a (gen_stored.py).

This file does not pin the whole ztlearn/ tree, does not pin block.py by a digest and does not say that no other file changed: that is verified
by reading (V-01)."""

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

import f9common as common

ROOT        = common.ROOT
PACKAGE     = os.path.join(ROOT, 'ztlearn', 'dl', 'layers', 'transformer')
MIXTURE     = os.path.join(PACKAGE, 'mixture.py')
BLOCK       = os.path.join(PACKAGE, 'block.py')
LAYERS_INIT = 'ztlearn/dl/layers/__init__.py'
PKG_INIT    = 'ztlearn/dl/layers/transformer/__init__.py'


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


@pytest.mark.parametrize('name', ['MixtureOfExperts', 'top_k', 'gate_weights', 'feed_forward'])
def test_ac11_the_docs_name_each_term_as_a_whole_word(name):
    """AC-11 / FR-08: the .rst files under docs/source/ name MixtureOfExperts, top_k, gate_weights and feed_forward as whole words."""
    assert any(whole_word(name).search(t) for t in docs().values()), name + ' is not named in docs/source/'


def test_ac11_the_docs_describe_the_new_argument_of_the_block():
    """AC-11 / FR-08: some .rst text names TransformerBlock and, within 3000 characters of it, feed_forward and MixtureOfExperts (the argument is described, not only listed)."""
    pattern = whole_word('TransformerBlock')
    found = False
    for text in docs().values():
        for m in pattern.finditer(text):
            window = text[max(0, m.start() - 3000): m.end() + 3000]
            found = found or (whole_word('feed_forward').search(window) and whole_word('MixtureOfExperts').search(window))
    assert found, 'no .rst text describes the feed_forward argument of TransformerBlock'


def test_ac11_the_class_docstring_says_every_expert_is_computed_for_every_position_and_cites_a_reference():
    """AC-11 / section 3 / V-02: the docstring of MixtureOfExperts is more than a line, says that every expert is computed for every position (the words 'every expert' and 'every position'), has a reference section and a line with a URL (http:// or https://)."""
    from ztlearn.dl import layers
    doc = inspect.getdoc(getattr(layers, 'MixtureOfExperts')) or ''
    assert len(doc) > 400
    low = doc.lower()
    assert 'every expert' in low and 'every position' in low
    assert 'reference' in low
    assert any(re.search(r'https?://\S+', line) for line in doc.splitlines())


# ------------------------------------------------------------------ the two export files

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


def test_ac11_the_line_diff_checker_accepts_insertions_and_rejects_the_rest():
    """AC-11 (control of the checker): added lines pass; a deleted line, an altered line and a replaced line fail."""
    old = [sha(l.encode('utf-8')) for l in ['a = 1', 'def f():', '    return 2', '']]
    assert line_diff(old, '\n'.join(['a = 1', '# new', 'def f():', '    return 2', '']))[0] == []
    for lines in (['a = 1', 'def f():', ''], ['a = 1', 'def f():', '    return 3', ''], ['b = 1', 'def f():', '    return 2', '']):
        assert line_diff(old, '\n'.join(lines))[0]


def test_ac11_the_stored_digests_cover_the_two_export_files():
    """AC-11 (data): the stored per-line digests (taken at 5acfb2a) cover both __init__.py files; the layers one has more than 30 lines."""
    digests = stored('init_digests_5acfb2a.json')
    assert sorted(digests) == sorted([LAYERS_INIT, PKG_INIT]) and len(digests[LAYERS_INIT]) > 30 and len(digests[PKG_INIT]) > 10


@pytest.mark.parametrize('path', [LAYERS_INIT, PKG_INIT])
def test_ac11_an_export_file_differs_from_5acfb2a_by_inserted_lines_only(path):
    """AC-11 / section 6: ztlearn/dl/layers/__init__.py and ztlearn/dl/layers/transformer/__init__.py differ from 5acfb2a by inserted lines only (per-line digests: nothing removed, nothing altered), and the inserted lines name MixtureOfExperts."""
    problems, added = line_diff(stored('init_digests_5acfb2a.json')[path], read(path))
    assert problems == []
    assert any(whole_word('MixtureOfExperts').search(l) for l in added), added


def test_ac11_the_new_class_is_importable_from_both_export_files():
    """AC-11 / FR-01: MixtureOfExperts can be imported with `from ztlearn.dl.layers import MixtureOfExperts` and `from ztlearn.dl.layers.transformer import MixtureOfExperts`, and the earlier exports are still there."""
    from ztlearn.dl.layers import MixtureOfExperts as a
    from ztlearn.dl.layers.transformer import MixtureOfExperts as b
    assert a is b
    from ztlearn.dl.layers import FeedForward, TransformerBlock, PositionalEmbedding, PositionalEncoding
    from ztlearn.dl.layers.transformer import FeedForward as f2
    assert f2 is FeedForward


@pytest.mark.parametrize('name', ['numpy', 'torch'])
def test_ac11_backend_all_lists_equal_the_stored_lists(name):
    """AC-11 / section 6: the __all__ list of each backend equals the list stored at 5acfb2a exactly (same names, same order): no backend function is added."""
    common.need(name)
    module = importlib.import_module('ztlearn.backend.{}_backend'.format(name))
    assert list(module.__all__) == stored('backend_all_5acfb2a.json')[name]


def test_ac11_the_stored_all_lists_are_the_same_set_for_both_backends():
    """AC-11 (data): the stored __all__ lists (taken at 5acfb2a) have 119 unique names for each backend, the same set."""
    lists = stored('backend_all_5acfb2a.json')
    assert len(lists['numpy']) == len(lists['torch']) == len(set(lists['numpy'])) == 119
    assert sorted(lists['numpy']) == sorted(lists['torch'])


# ------------------------------------------------------------------ import and in-place rules for mixture.py and block.py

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


def test_ac11_the_rule_scanner_detects_what_it_looks_for():
    """Guard: the scanner flags numpy / torch imports in every form, augmented and subscript assignments, out= arguments, .T and array-method calls, and accepts plain code."""
    bad = ast.parse('import numpy as np\nfrom torch import nn\nimportlib.import_module("numpy")\nx += 1\ny[0] = 2\nz[1] += 3\nf(a, out = b)\na.T\na.sum()\nself.w.value.copy()\n')
    assert len(rule_problems(bad)) == 10
    assert rule_problems(ast.parse('import math\nfrom ztlearn import backend as B\nx = B.exp(y) * 2\nself.a = 1\nB.sum(a)\n[1, 2].copy()\nmath.fsum(a)\n')) == []


def test_ac11_mixture_py_exists_and_defines_the_class():
    """AC-11 / section 4: ztlearn/dl/layers/transformer/mixture.py exists and defines MixtureOfExperts at module level."""
    assert os.path.isfile(MIXTURE)
    assert 'MixtureOfExperts' in {n.name for n in ast.parse(read(MIXTURE)).body if isinstance(n, ast.ClassDef)}


@pytest.mark.parametrize('path', [MIXTURE, BLOCK], ids = ['mixture.py', 'block.py'])
def test_ac11_no_numpy_or_torch_import_no_in_place_write_no_transposed_attribute_no_array_method(path):
    """AC-11 / section 3: mixture.py and block.py import neither numpy nor torch and contain no in-place write (no augmented assignment, no subscript assignment, no out=), no .T attribute and no array-method call outside B (the rules of the earlier locked suites)."""
    assert rule_problems(ast.parse(read(path))) == []


@pytest.mark.parametrize('path', [MIXTURE, BLOCK], ids = ['mixture.py', 'block.py'])
def test_ac11_no_question_about_the_backend_or_the_mode(path):
    """AC-11 / section 3: neither file contains get_backend, set_backend, get_differentiation, set_differentiation, get_auto_engine, autodiff, ZTLEARN_BACKEND or ZTLEARN_DIFF."""
    text = read(path)
    for word in FORBIDDEN_WORDS:
        assert word not in text, '{} contains {}'.format(path, word)


def test_ac11_the_mixture_follows_the_composite_contract():
    """AC-11 / FR-03 / section 6: the class body of MixtureOfExperts never calls add_parameter and does call build_sublayer, and it defines backward and forward."""
    node = [n for n in ast.parse(read(MIXTURE)).body if isinstance(n, ast.ClassDef) and n.name == 'MixtureOfExperts'][0]
    calls = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            f = sub.func
            calls.add(f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None)
    assert 'add_parameter' not in calls and 'build_sublayer' in calls
    assert {n.name for n in node.body if isinstance(n, ast.FunctionDef)} >= {'forward', 'backward'}
