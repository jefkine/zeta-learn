# -*- coding: utf-8 -*-
"""REFAC-006 AC-22, AC-27: syntax-tree scan and documentation."""

import ast
import os

import pytest

import a6common as common

LIB  = os.path.join(common.ROOT, 'ztlearn')
DOCS = os.path.join(common.ROOT, 'docs')

L_CLASSES = ['Activation', 'Dense', 'Dropout', 'Flatten', 'Reshape', 'UpSampling2D', 'Embedding', 'MaxPooling2D',
             'AveragePool2D', 'Conv2D', 'ConvLoop2D', 'ConvToeplitzMat', 'BatchNormalization', 'LayerNormalization1D',
             'RNN', 'GRU', 'LSTM']


def py_files(folder):
    out = []
    for base, dirs, names in os.walk(folder):
        dirs[:] = [d for d in dirs if d != '__pycache__']
        out += [os.path.join(base, n) for n in names if n.endswith('.py')]
    return sorted(out)


def parse(path):
    with open(path, encoding = 'utf-8') as f:
        return ast.parse(f.read(), filename = path)


def numpy_imports(tree):
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names if a.name.split('.')[0] == 'numpy']
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or '').split('.')[0] == 'numpy':
            found.append(node.module)
        elif isinstance(node, ast.Call):
            f    = node.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
            if name in ('__import__', 'import_module') and node.args and isinstance(node.args[0], ast.Constant) \
                    and isinstance(node.args[0].value, str) and node.args[0].value.split('.')[0] == 'numpy':
                found.append(node.args[0].value)
    return found


def test_ac22_autodiff_package_exists_and_imports_no_numpy():
    """AC-22: ztlearn/autodiff/ exists, holds code, and no file under it imports numpy."""
    folder = os.path.join(LIB, 'autodiff')
    files  = py_files(folder)
    assert os.path.isfile(os.path.join(folder, '__init__.py')), 'ztlearn/autodiff/__init__.py does not exist'
    assert len(files) >= 2, files
    for path in files:
        assert not numpy_imports(parse(path)), path


def autodiff_references(tree, path):
    """ imports of ztlearn.autodiff (absolute or relative) and uses of get_differentiation / set_differentiation """
    parts   = os.path.relpath(path, common.ROOT)[:-3].split(os.sep)
    package = parts[:-1]
    found   = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names if a.name.split('.')[:2] == ['ztlearn', 'autodiff']]
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                module = (node.module or '').split('.')
            else:
                base   = package[:len(package) - (node.level - 1)]
                module = base + ((node.module or '').split('.') if node.module else [])
            if module[:2] == ['ztlearn', 'autodiff']:
                found.append('from {} import ...'.format('.'.join(module)))
            if module == ['ztlearn'] and any(a.name == 'autodiff' for a in node.names):
                found.append('from ztlearn import autodiff')
        names = []
        if isinstance(node, ast.Name):
            names.append(node.id)
        elif isinstance(node, ast.Attribute):
            names.append(node.attr)
        elif isinstance(node, ast.alias):
            names.append(node.name)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            names.append(node.value)
        found += [n for n in names if n in ('get_differentiation', 'set_differentiation')]
    return found


def test_ac22_only_backend_autodiff_and_models_know_the_mode():
    """AC-22: outside ztlearn/backend/, ztlearn/autodiff/, ztlearn/differentiation/ and ztlearn/dl/models/, no file under ztlearn/ imports
    ztlearn.autodiff or references get_differentiation / set_differentiation."""
    allowed = [os.path.join(LIB, d) + os.sep for d in ('backend', 'autodiff', 'differentiation', os.path.join('dl', 'models'))]
    checked = [p for p in py_files(LIB) if not any(p.startswith(a) for a in allowed)]
    assert len(checked) >= 25
    problems = {}
    for path in checked:
        found = autodiff_references(parse(path), path)
        if found:
            problems[os.path.relpath(path, common.ROOT)] = found
    assert not problems, problems


def test_ac22_scan_detects_what_it_looks_for():
    """Guard: the scanner finds an import and a reference in sample code."""
    sample = ast.parse('from ztlearn import autodiff\nfrom ztlearn.backend import get_differentiation\nimport numpy\n')
    assert autodiff_references(sample, os.path.join(LIB, 'x.py'))
    assert numpy_imports(sample) == ['numpy']


def test_ac22_hand_written_backward_methods_remain():
    """AC-22: every class of L still defines backward."""
    from ztlearn.dl import layers
    missing = [n for n in L_CLASSES if 'backward' not in vars(getattr(layers, n))]
    assert not missing, missing


# ------------------------------------------------------------------ AC-27

TOKENS = ['ZTLEARN_DIFF', 'set_differentiation', 'manual', 'auto', 'Variable', 'record', 'backward', 'gradient']


def test_ac27_a_docs_source_page_describes_the_choice_and_is_linked():
    """AC-27: a page under docs/source/ mentions ZTLEARN_DIFF, set_differentiation, manual, auto, Variable, record,
    backward and gradient, and docs/index.rst links it."""
    source = os.path.join(DOCS, 'source')
    pages  = []
    for name in sorted(os.listdir(source)):
        if name.endswith('.rst'):
            with open(os.path.join(source, name), encoding = 'utf-8') as f:
                text = f.read()
            if all(t in text for t in TOKENS):
                pages.append(name[:-4])
    assert pages, 'no page under docs/source/ mentions all of: ' + ', '.join(TOKENS)
    with open(os.path.join(DOCS, 'index.rst'), encoding = 'utf-8') as f:
        index = f.read()
    assert any(('source/' + page) in index for page in pages), pages
