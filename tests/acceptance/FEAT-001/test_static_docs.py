# -*- coding: utf-8 -*-
"""FEAT-001 AC-15: static checks (backend lists, imports in containers.py and base.py, the differentiation package, exports,
docstrings, tests/unit text rule, documentation)."""

import ast
import importlib
import inspect
import json
import os

import pytest

import f1common as common

ROOT   = common.ROOT
LAYERS = os.path.join(ROOT, 'ztlearn', 'dl', 'layers')


def stored_lists():
    with open(os.path.join(common.HERE, 'backend_all_1682a61.json')) as f:
        return json.load(f)


def test_ac15_stored_lists_have_the_same_names_in_both_backends():
    """AC-15 (data): the stored copy of the two __all__ lists (taken at 1682a61) is non-empty and has the same set of names for both backends."""
    lists = stored_lists()
    assert len(lists['numpy']) == len(lists['torch']) > 100
    assert sorted(lists['numpy']) == sorted(lists['torch'])


@pytest.mark.parametrize('name', ['numpy', 'torch'])
def test_ac15_backend_all_lists_are_unchanged(name):
    """AC-15: the __all__ list of each backend module, with the names that are not in the stored copy removed, is the stored copy
    (same names, same order). Names may be added; none may be removed, renamed or moved (changed by FEAT-002, section 7)."""
    if name == 'torch':
        pytest.importorskip('torch')
    module = importlib.import_module('ztlearn.backend.{}_backend'.format(name))
    stored = stored_lists()[name]
    assert [n for n in module.__all__ if n in set(stored)] == stored


@pytest.mark.parametrize('filename', ['containers.py', 'base.py'])
def test_ac15_no_numpy_torch_autodiff_import_and_no_backend_branching(filename):
    """AC-15: containers.py and base.py import neither numpy, torch nor ztlearn.autodiff and call neither get_backend nor get_differentiation."""
    path = os.path.join(LAYERS, filename)
    assert os.path.exists(path), path + ' does not exist'
    with open(path) as f:
        tree = ast.parse(f.read())
    for node in ast.walk(tree):
        modules = []
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [('.' * node.level) + (node.module or '')] + [(node.module or '') + '.' + alias.name for alias in node.names]
        for module in modules:
            top = module.lstrip('.').split('.')[0]
            assert top not in ('numpy', 'torch'), '{} imports {} at line {}'.format(filename, module, node.lineno)
            assert 'autodiff' not in module.split('.'), '{} imports {} at line {}'.format(filename, module, node.lineno)
        if isinstance(node, ast.Attribute):
            assert node.attr not in ('get_backend', 'get_differentiation'), '{} at line {}'.format(node.attr, node.lineno)
        elif isinstance(node, ast.Name):
            assert node.id not in ('get_backend', 'get_differentiation'), '{} at line {}'.format(node.id, node.lineno)


def test_ac15_differentiation_package_does_not_contain_torch():
    """AC-15: no file of ztlearn/differentiation/ contains the string torch."""
    folder = os.path.join(ROOT, 'ztlearn', 'differentiation')
    files  = [os.path.join(folder, n) for n in os.listdir(folder) if n.endswith('.py')]
    assert files
    for path in files:
        with open(path) as f:
            assert 'torch' not in f.read(), path


def test_ac15_the_containers_are_exported_and_documented():
    """AC-15: Stack and Residual are importable from ztlearn.dl.layers and both have docstrings; Residual cites the residual-network paper's idea with its equation."""
    from ztlearn.dl.layers import Stack, Residual, Layer
    assert issubclass(Stack, Layer) and issubclass(Residual, Layer)
    for cls in (Stack, Residual):
        assert len(inspect.getdoc(cls) or '') > 80, cls.__name__
    assert 'residual' in inspect.getdoc(Residual).lower()


def test_ac15_the_layer_api_exists():
    """AC-15 (4.1, 4.3): Layer.build_sublayer, Layer.sublayers, Layer.iter_layers and Sequential.all_layers exist."""
    from ztlearn.dl.layers import Layer
    from ztlearn.dl.models import Sequential
    for owner, name in ((Layer, 'build_sublayer'), (Layer, 'sublayers'), (Layer, 'iter_layers'), (Sequential, 'all_layers')):
        assert callable(getattr(owner, name, None)), '{}.{}'.format(owner.__name__, name)
    assert list(inspect.signature(Layer.build_sublayer).parameters)[1:] == ['short_name', 'layer', 'input_shape']


def test_ac15_no_file_under_tests_unit_contains_skip_or_xfail():
    """AC-15: no file under tests/unit/ contains the text skip or xfail."""
    found = []
    for folder, dirs, names in os.walk(os.path.join(ROOT, 'tests', 'unit')):
        dirs[:] = [d for d in dirs if d != '__pycache__']
        for name in names:
            path = os.path.join(folder, name)
            with open(path, errors = 'replace') as f:
                text = f.read()
            if 'skip' in text or 'xfail' in text:
                found.append(os.path.relpath(path, ROOT))
    assert found == []


def test_ac15_the_layers_docs_page_mentions_residual_stack_and_build_sublayer():
    """AC-15: the docs page for layers (docs/source/ztlearn.dl.layers.rst) mentions Residual, Stack and build_sublayer."""
    path = os.path.join(ROOT, 'docs', 'source', 'ztlearn.dl.layers.rst')
    with open(path) as f:
        text = f.read()
    for word in ('Residual', 'Stack', 'build_sublayer'):
        assert word in text, word
