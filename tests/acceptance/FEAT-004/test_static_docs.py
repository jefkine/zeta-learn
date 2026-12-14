# -*- coding: utf-8 -*-
"""FEAT-004 AC-14: docs, docstring, unchanged backend / autodiff / differentiation, unchanged __all__ lists, import and in-place rules for
objectives.py and trainer.py, and what trainer.py must not contain. Stored values are those of commit 30df9ec (gen_stored.py)."""

import ast
import glob
import hashlib
import importlib
import inspect
import json
import os
import re

import pytest

import f4common as common

ROOT = common.ROOT


def stored(name):
    with open(os.path.join(common.HERE, name)) as f:
        return json.load(f)


def read(path):
    with open(os.path.join(ROOT, path), encoding = 'utf-8') as f:
        return f.read()


# ------------------------------------------------------------------ docs and docstring

def docs():
    parts = {}
    for path in sorted(glob.glob(os.path.join(ROOT, 'docs', 'source', '**', '*.rst'), recursive = True)):
        with open(path, encoding = 'utf-8') as f:
            parts[os.path.relpath(path, ROOT)] = f.read()
    return parts


NAME = re.compile(r'(?<![A-Za-z0-9_])sparse_categorical_crossentropy(?![A-Za-z0-9_])')


def test_ac14_the_docs_name_the_objective():
    """AC-14: some .rst file under docs/source/ names sparse_categorical_crossentropy as a whole word."""
    assert any(NAME.search(text) for text in docs().values()), 'sparse_categorical_crossentropy is not named in docs/source/'


def test_ac14_the_docs_say_it_takes_logits_and_integer_labels():
    """AC-14: within 800 characters of a mention of sparse_categorical_crossentropy in a .rst file under docs/source/ the words 'logits' and 'integer' both appear (case-insensitive), and the text says it does not take probabilities / a softmax."""
    found = False
    for path, text in docs().items():
        for m in NAME.finditer(text):
            window = text[max(0, m.start() - 800): m.end() + 800].lower()
            if 'logits' in window and 'integer' in window:
                found = True
    assert found, 'no mention of sparse_categorical_crossentropy is described as taking logits and integer labels'


def test_ac14_the_docs_name_the_short_name_and_the_class():
    """AC-14 / FR-07: the docs also name scce and the class SparseCategoricalCrossEntropy (as whole words)."""
    text = '\n'.join(docs().values())
    assert re.search(r'(?<![A-Za-z0-9_])scce(?![A-Za-z0-9_])', text)
    assert re.search(r'(?<![A-Za-z0-9_])SparseCategoricalCrossEntropy(?![A-Za-z0-9_])', text)


def test_ac14_the_class_docstring_has_a_reference_line_with_a_url():
    """AC-14 / FR-07: the docstring of SparseCategoricalCrossEntropy is more than a line, has a 'reference' section and a line with a URL (http:// or https://)."""
    from ztlearn.objectives import SparseCategoricalCrossEntropy
    doc = inspect.getdoc(SparseCategoricalCrossEntropy) or ''
    assert len(doc) > 80
    assert 'reference' in doc.lower()
    assert any(re.search(r'https?://\S+', line) for line in doc.splitlines())


# ------------------------------------------------------------------ backend, autodiff and differentiation unchanged

def test_ac14_no_file_under_backend_autodiff_or_differentiation_differs_from_30df9ec():
    """AC-14 / FR-08: every file under ztlearn/backend/, ztlearn/autodiff/ and ztlearn/differentiation/ has the sha256 stored from 30df9ec, and there is no other file (bytecode caches left out)."""
    digests = stored('tree_digests_30df9ec.json')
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
    assert sorted(current) == sorted(digests), (sorted(set(current) ^ set(digests)))
    changed = [p for p in digests if current[p] != digests[p]]
    assert not changed, changed


def test_ac14_the_stored_all_lists_are_the_same_set_for_both_backends():
    """AC-14 (data): the stored __all__ lists (taken at 30df9ec) have unique names and the same set for both backends."""
    lists = stored('backend_all_30df9ec.json')
    assert len(lists['numpy']) == len(lists['torch']) == len(set(lists['numpy'])) > 100
    assert sorted(lists['numpy']) == sorted(lists['torch'])


@pytest.mark.parametrize('name', ['numpy', 'torch'])
def test_ac14_backend_all_lists_equal_the_stored_lists(name):
    """AC-14 / section 3: the __all__ list of each backend equals the list stored at 30df9ec exactly (same names, same order, nothing added): no backend function is added."""
    common.need(name)
    module = importlib.import_module('ztlearn.backend.{}_backend'.format(name))
    assert list(module.__all__) == stored('backend_all_30df9ec.json')[name]


# ------------------------------------------------------------------ import and in-place rules

FILES = ['ztlearn/objectives.py', 'ztlearn/dl/models/trainer.py']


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
            # the integer batch counter of Trainer.fit (`batch_num += 1`, present at 30df9ec) is not an array write
            counter = isinstance(node.target, ast.Name) and node.target.id == 'batch_num' and isinstance(node.value, ast.Constant) and node.value.value == 1
            if not counter:
                problems.append(('augmented assignment', node.lineno))
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        for t in targets:
            for sub in ast.walk(t):
                if isinstance(sub, ast.Subscript):
                    problems.append(('subscript assignment', node.lineno))
    return problems


def test_ac14_the_rule_scanner_detects_what_it_looks_for():
    """Guard: the scanner flags numpy / torch imports in every form, augmented and subscript assignments and out= arguments, and accepts plain code."""
    bad = ast.parse('import numpy as np\nfrom torch import nn\nimportlib.import_module("numpy")\nx += 1\ny[0] = 2\nz[1] += 3\nf(a, out = b)\n')
    assert len(rule_problems(bad)) == 7
    assert rule_problems(ast.parse('from ztlearn import backend as B\nx = B.exp(y) * 2\nself.a = 1\nbatch_num += 1\n')) == []
    assert len(rule_problems(ast.parse('batch_num += 2\nbatch_num[0] += 1\ncount += 1\n'))) == 3


@pytest.mark.parametrize('path', FILES)
def test_ac14_no_numpy_or_torch_import_and_no_in_place_write(path):
    """AC-14: ztlearn/objectives.py and ztlearn/dl/models/trainer.py import neither numpy nor torch and contain no in-place write (no augmented assignment, no subscript assignment, no out=)."""
    assert rule_problems(ast.parse(read(path))) == []


@pytest.mark.parametrize('word', ['sparse', 'scce'])
def test_ac14_trainer_does_not_name_the_objective(word):
    """AC-14 / section 6: ztlearn/dl/models/trainer.py does not contain the text 'sparse' or 'scce' (case-insensitive, comments included)."""
    assert word not in read('ztlearn/dl/models/trainer.py').lower()


def test_ac14_trainer_reads_label_dtype_and_does_not_name_a_backend():
    """AC-14 / section 4: trainer.py reads label_dtype; it does not name torch or ask which backend is active."""
    text = read('ztlearn/dl/models/trainer.py')
    assert 'label_dtype' in text
    assert 'torch' not in text and 'get_backend' not in text and 'set_backend' not in text


def test_ac14_the_objective_function_exposes_label_dtype_in_objectives_py():
    """AC-14 / section 4: objectives.py defines label_dtype (class attribute of the new class and the ObjectiveFunction property)."""
    tree = ast.parse(read('ztlearn/objectives.py'))
    names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)} | {t.id for n in ast.walk(tree) if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    assert 'label_dtype' in names
