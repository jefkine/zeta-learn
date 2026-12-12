# -*- coding: utf-8 -*-
"""REFAC-003 AC-13, AC-14, AC-16, AC-22: rules checked on the syntax tree and on files."""

import ast
import os
import re
import sys

import pytest

from carried003_common import ROOT

LIB = os.path.join(ROOT, 'ztlearn')

FORBIDDEN_METHODS = {'sum', 'mean', 'reshape', 'astype', 'copy', 'transpose', 'dot', 'flatten', 'ravel', 'squeeze',
                     'fill', 'argmax', 'max', 'min', 'var', 'std', 'clip', 'repeat', 'tolist'}
LITERALS = (ast.List, ast.Dict, ast.Set, ast.Tuple)


def checked_files():
    """ .py files under ztlearn/ outside ztlearn/backend/, ztlearn/datasets/ and utils/plot_utils.py """
    files = []
    for folder, dirs, names in os.walk(LIB):
        dirs[:] = [d for d in dirs if d != '__pycache__']
        rel = os.path.relpath(folder, LIB)
        top = rel.split(os.sep)[0]
        if top in ('backend', 'datasets'):
            continue
        for name in names:
            path = os.path.join(folder, name)
            if name.endswith('.py') and os.path.relpath(path, LIB) != os.path.join('utils', 'plot_utils.py'):
                files.append(path)
    return sorted(files)


def parse(path):
    with open(path, encoding = 'utf-8') as f:
        return ast.parse(f.read(), filename = path)


def module_package(path):
    """ dotted package that relative imports in this file are resolved against """
    parts = os.path.relpath(path, ROOT)[:-3].split(os.sep)
    return parts[:-1]


def test_scan_covers_the_library():
    """Guard: the scan finds the library files, so an empty scan cannot pass."""
    names = [os.path.relpath(p, LIB) for p in checked_files()]
    assert len(names) >= 25, names
    for expected in ('optimizers.py', os.path.join('dl', 'layers', 'convolutional.py'),
                     os.path.join('utils', 'data_utils.py'), os.path.join('ml', 'decomposition', 'pca.py')):
        assert expected in names


# ------------------------------------------------------------------ AC-13

def numpy_import_problems(tree):
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            problems += ['import ' + a.name for a in node.names if a.name.split('.')[0] == 'numpy']
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or '').split('.')[0] == 'numpy':
            problems.append('from {} import ...'.format(node.module))
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
            if name in ('__import__', 'import_module') and node.args:
                first = node.args[0]
                if isinstance(first, ast.Constant) and isinstance(first.value, str) and first.value.split('.')[0] == 'numpy':
                    problems.append('{}({!r})'.format(name, first.value))
    return problems


def backend_import_problems(tree, path):
    problems = []
    package  = module_package(path)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith('ztlearn.backend.numpy_backend'):
                    problems.append('import ' + alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[:len(package) - (node.level - 1)]
                full = '.'.join(base + ([node.module] if node.module else []))
            else:
                full = node.module or ''
            if full.startswith('ztlearn.backend.numpy_backend'):
                problems.append('from {} import ...'.format(full))
            elif full == 'ztlearn.backend':
                bad = [a.name for a in node.names if a.name != 'reference']
                if bad:
                    problems.append('from ztlearn.backend import ' + ', '.join(bad))
    return problems


def test_ac13_no_numpy_import_outside_backend_datasets_plot_utils():
    """AC-13: no import of numpy in any form in the checked files."""
    found = {}
    for path in checked_files():
        problems = numpy_import_problems(parse(path))
        if problems:
            found[os.path.relpath(path, ROOT)] = problems
    assert not found, found


def test_ac13_no_function_imports_from_the_backend():
    """AC-13: no `from ztlearn.backend import <function>` and no import from numpy_backend."""
    found = {}
    for path in checked_files():
        problems = backend_import_problems(parse(path), path)
        if problems:
            found[os.path.relpath(path, ROOT)] = problems
    assert not found, found


# ------------------------------------------------------------------ AC-14

def stdlib_module_names(tree):
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {(a.asname or a.name).split('.')[0] for a in node.names if a.name.split('.')[0] in sys.stdlib_module_names}
    return names


def rule_problems(tree):
    """ (rule, line) for each violation of AC-14 """
    stdlib   = stdlib_module_names(tree)
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            problems += [('out= argument', node.lineno) for k in node.keywords if k.arg == 'out']
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr in FORBIDDEN_METHODS:
                owner = func.value
                allowed = (isinstance(owner, ast.Name) and (owner.id == 'B' or owner.id in stdlib)) or isinstance(owner, LITERALS)
                if not allowed:
                    problems.append(('method .{}()'.format(func.attr), node.lineno))
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Subscript):
            problems.append(('augmented assignment to a subscript', node.lineno))
        elif isinstance(node, ast.Attribute) and node.attr == 'T':
            problems.append(('attribute .T', node.lineno))
    return problems


def test_ac14_syntax_rules_in_checked_files():
    """AC-14: no out= argument, no subscript augmented assignment, no forbidden array method, no .T."""
    found = {}
    for path in checked_files():
        problems = rule_problems(parse(path))
        if problems:
            found[os.path.relpath(path, ROOT)] = problems
    assert not found, found


def test_ac14_checker_detects_each_violation():
    """Guard: the checker used above flags what the spec says it must flag (and not B calls)."""
    bad = ast.parse('\n'.join(['f(x, out = y)', 'x[0] += 1', 'a.sum()', 'a.reshape(2)', 'a.copy()', 'a.T', 'self.w.value.max()']))
    assert len(rule_problems(bad)) == 7
    good = ast.parse('B.sum(a)\nB.max(a)\n[1, 2].copy()\nx += 1\nx[0]\n')
    assert rule_problems(good) == []


# ------------------------------------------------------------------ AC-16

BACKEND_DIR = os.path.join(LIB, 'backend')
BANNED_STRINGS = ['add.at', 'threadpoolctl', 'set_num_threads', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']


def backend_sources():
    return {name: open(os.path.join(BACKEND_DIR, name), encoding = 'utf-8').read()
            for name in sorted(os.listdir(BACKEND_DIR)) if name.endswith('.py') and name != 'reference.py'}


def test_ac16_backend_sources_have_no_banned_strings():
    """AC-16: numpy_backend.py and the other backend modules (not reference.py) avoid the banned strings."""
    sources = backend_sources()
    assert 'numpy_backend.py' in sources and '__init__.py' in sources
    found = {name: [s for s in BANNED_STRINGS if s in text] for name, text in sources.items()}
    assert not {k: v for k, v in found.items() if v}, found


def test_ac16_reference_module_exists_with_indices_functions():
    """Section 4.3: the fancy-indexing im2col_indices and col2im_indices live in backend/reference.py."""
    from ztlearn.backend import reference
    assert callable(reference.im2col_indices) and callable(reference.col2im_indices)


def test_ac16_backend_exports_no_numpy_module():
    """AC-16: no exported attribute is the numpy module."""
    import numpy
    from ztlearn import backend
    from ztlearn.backend import numpy_backend
    for name in dir(backend):
        assert getattr(backend, name, None) is not numpy, 'ztlearn.backend.' + name
    for name in numpy_backend.__all__:
        assert getattr(numpy_backend, name) is not numpy, name


def test_ac16_all_is_callable_and_documented():
    """AC-16: numpy_backend.__all__ exists, every name is callable and appears in docs/source/backend.rst."""
    from ztlearn.backend import numpy_backend
    assert isinstance(numpy_backend.__all__, (list, tuple)) and len(numpy_backend.__all__) >= 60
    assert len(set(numpy_backend.__all__)) == len(numpy_backend.__all__)
    with open(os.path.join(ROOT, 'docs', 'source', 'backend.rst'), encoding = 'utf-8') as f:
        doc = f.read()
    for name in numpy_backend.__all__:
        assert callable(getattr(numpy_backend, name)), name
        assert re.search(r'(?<![A-Za-z0-9_]){}(?![A-Za-z0-9_])'.format(re.escape(name)), doc), 'not in backend.rst: ' + name


def test_ac16_every_exported_name_is_a_package_attribute():
    """Section 4.1: every function of the surface is an attribute of the package."""
    from ztlearn import backend
    from ztlearn.backend import numpy_backend
    assert [n for n in numpy_backend.__all__ if not hasattr(backend, n)] == []


# ------------------------------------------------------------------ AC-22

def test_ac22_backend_page_exists_is_in_the_index_and_describes_the_backend():
    """AC-22: docs/source/backend.rst exists, is included from the docs index and describes selection,
    function groups, primitives and the rules of section 4.4."""
    page = os.path.join(ROOT, 'docs', 'source', 'backend.rst')
    assert os.path.isfile(page)
    with open(os.path.join(ROOT, 'docs', 'index.rst'), encoding = 'utf-8') as f:
        index = f.read()
    assert re.search(r'^\s+(\S+/)?backend\s*$', index, re.M), 'backend page is not listed in a toctree of docs/index.rst'

    with open(page, encoding = 'utf-8') as f:
        text = f.read()
    for needle in ('ZTLEARN_BACKEND', 'set_backend', 'get_backend', 'floatx', 'conv2d_forward', 'max_pool2d_forward',
                   'avg_pool2d_forward', 'embedding_lookup', 'iadd', 'isub', 'imul', 'numpy_backend'):
        assert needle in text, needle
    lowered = text.lower()
    for group in ('creation', 'elementwise', 'reduction', 'linear algebra', 'shape', 'random'):
        assert group in lowered, group
    assert 'in-place' in lowered or 'in place' in lowered
    assert 'import numpy' in lowered or 'imports numpy' in lowered
