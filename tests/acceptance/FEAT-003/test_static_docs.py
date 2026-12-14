# -*- coding: utf-8 -*-
"""FEAT-003 AC-12: docs, docstrings, unchanged backend and autodiff, unchanged __all__ lists, import and in-place rules, and
LayerNormalization1D unchanged (bit-identical to values stored at 97c1770)."""

import ast
import glob
import hashlib
import importlib
import inspect
import json
import os
import re

import numpy as np
import pytest

import f3common as common

ROOT = common.ROOT


def stored(name):
    with open(os.path.join(common.HERE, name)) as f:
        return json.load(f)


# ------------------------------------------------------------------ docs and docstrings

def docs_text():
    parts = []
    for path in sorted(glob.glob(os.path.join(ROOT, 'docs', 'source', '**', '*.rst'), recursive = True)):
        with open(path, encoding = 'utf-8') as f:
            parts.append(f.read())
    return '\n'.join(parts)


@pytest.mark.parametrize('name', ['LayerNormalization', 'RMSNorm', 'GELU', 'SiLU'])
def test_ac12_the_docs_name_each_new_class(name):
    """AC-12 / FR-07: the files under docs/source/ name LayerNormalization, RMSNorm, GELU and SiLU as whole words (LayerNormalization1D does not count for LayerNormalization)."""
    assert re.search(r'(?<![A-Za-z0-9_])' + name + r'(?![A-Za-z0-9_])', docs_text()), name + ' is not named in docs/source/'


def new_classes():
    from ztlearn import activations
    from ztlearn.dl import layers
    return {'GELU': activations.GELU, 'SiLU': activations.SiLU, 'LayerNormalization': layers.LayerNormalization, 'RMSNorm': layers.RMSNorm}


@pytest.mark.parametrize('name', ['GELU', 'SiLU', 'LayerNormalization', 'RMSNorm'])
def test_ac12_each_class_has_a_docstring_with_a_reference_url(name):
    """AC-12 / FR-07: the docstring of each of the four classes is more than a line and contains a reference line with a URL (http:// or https://)."""
    doc = inspect.getdoc(new_classes()[name]) or ''
    assert len(doc) > 80, name
    assert any(re.search(r'https?://\S+', line) for line in doc.splitlines()), name + ' has no line with a URL'
    assert 'reference' in doc.lower(), name + ' has no reference section'


# ------------------------------------------------------------------ backend and autodiff unchanged

def test_ac12_no_file_under_backend_or_autodiff_differs_from_97c1770():
    """AC-12 / FR-08: every file under ztlearn/backend/ and ztlearn/autodiff/ has the sha256 stored from 97c1770, and there is no other file (bytecode caches left out)."""
    digests = stored('tree_digests_97c1770.json')
    current = {}
    for folder in ('backend', 'autodiff'):
        for base, dirs, names in os.walk(os.path.join(ROOT, 'ztlearn', folder)):
            dirs[:] = [d for d in dirs if d != '__pycache__']
            for n in names:
                if n.endswith('.pyc'):
                    continue
                path = os.path.join(base, n)
                with open(path, 'rb') as f:
                    current[os.path.relpath(path, ROOT).replace(os.sep, '/')] = hashlib.sha256(f.read()).hexdigest()
    assert sorted(current) == sorted(digests), (sorted(set(current) ^ set(digests)))
    changed = [p for p in digests if current[p] != digests[p]]
    assert not changed, changed


def test_ac12_stored_lists_have_119_names():
    """AC-12 (data): the stored __all__ lists (taken at 97c1770) have 119 unique names for each backend, the same set."""
    lists = stored('backend_all_97c1770.json')
    assert len(lists['numpy']) == len(lists['torch']) == len(set(lists['numpy'])) == 119
    assert sorted(lists['numpy']) == sorted(lists['torch'])


@pytest.mark.parametrize('name', ['numpy', 'torch'])
def test_ac12_backend_all_lists_equal_the_stored_lists(name):
    """AC-12 / section 3: the __all__ list of each backend equals the list stored at 97c1770 exactly (same names, same order, nothing added)."""
    common.need(name)
    module = importlib.import_module('ztlearn.backend.{}_backend'.format(name))
    assert list(module.__all__) == stored('backend_all_97c1770.json')[name]


# ------------------------------------------------------------------ import and in-place rules

FILES = ['ztlearn/activations.py', 'ztlearn/dl/layers/normalization.py']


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


def test_ac12_the_rule_scanner_detects_what_it_looks_for():
    """Guard: the scanner flags numpy / torch imports in every form, augmented and subscript assignments and out= arguments, and accepts plain code."""
    bad = ast.parse('import numpy as np\nfrom torch import nn\nimportlib.import_module("numpy")\nx += 1\ny[0] = 2\nz[1] += 3\nf(a, out = b)\n')
    assert len(rule_problems(bad)) == 7
    assert rule_problems(ast.parse('from ztlearn import backend as B\nx = B.erf(y) * 2\nself.a = 1\n')) == []


@pytest.mark.parametrize('path', FILES)
def test_ac12_no_numpy_or_torch_import_and_no_in_place_write(path):
    """AC-12: ztlearn/activations.py and ztlearn/dl/layers/normalization.py import neither numpy nor torch and contain no in-place write (no augmented assignment, no subscript assignment, no out=)."""
    with open(os.path.join(ROOT, path), encoding = 'utf-8') as f:
        tree = ast.parse(f.read())
    assert rule_problems(tree) == []


# ------------------------------------------------------------------ LayerNormalization1D unchanged

@pytest.mark.parametrize('case', [c[0] for c in common.LN1D_CASES])
def test_ac12_layer_normalization_1d_gives_the_stored_results_bit_for_bit(case):
    """AC-12 / FR-08: LayerNormalization1D forward output, input gradient and parameter gradients are bit-identical to the values stored from commit 97c1770 (numpy, manual; float32 and float64)."""
    records = common.ln1d_records()
    want    = stored('ln1d_97c1770.json')
    assert sorted(records) == sorted(want)
    for key in ('y', 'dx', 'gamma', 'beta'):
        got, ref = common.decode(records[case][key]), common.decode(want[case][key])
        assert got.dtype == ref.dtype and got.shape == ref.shape, key
        assert np.array_equal(got, ref), '{} {} differs from 97c1770'.format(case, key)
