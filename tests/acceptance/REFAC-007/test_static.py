# -*- coding: utf-8 -*-
"""REFAC-007 AC-09 (syntax-tree scan), AC-13 (documentation) and the version check."""

import ast
import os

import a7common as common

LIB  = os.path.join(common.ROOT, 'ztlearn')
DIFF = os.path.join(LIB, 'differentiation')
DOCS = os.path.join(common.ROOT, 'docs')


def py_files(folder):
    out = []
    for base, dirs, names in os.walk(folder):
        dirs[:] = [d for d in dirs if d != '__pycache__']
        out += [os.path.join(base, n) for n in names if n.endswith('.py')]
    return sorted(out)


def parse(path):
    with open(path, encoding = 'utf-8') as f:
        return ast.parse(f.read(), filename = path)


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


def scan(paths):
    problems = {}
    for path in paths:
        found = autodiff_references(parse(path), path)
        if found:
            problems[os.path.relpath(path, common.ROOT)] = found
    return problems


# ------------------------------------------------------------------ AC-09

def test_ac09_scanner_detects_what_it_looks_for():
    """Guard: the scanners find an import, a reference and a numpy import in sample code."""
    sample = ast.parse('from ztlearn import autodiff\nfrom ztlearn.backend import get_differentiation\nimport numpy\n')
    assert autodiff_references(sample, os.path.join(LIB, 'dl', 'x.py'))
    assert numpy_imports(sample) == ['numpy']
    rel = ast.parse('from ...autodiff import record\n')
    assert autodiff_references(rel, os.path.join(LIB, 'dl', 'models', 'x.py'))


def test_ac09_nothing_under_dl_knows_the_tape_or_the_mode():
    """AC-09: no file under ztlearn/dl/ (trainer and sequential included) imports ztlearn.autodiff or refers to
    get_differentiation / set_differentiation."""
    files = py_files(os.path.join(LIB, 'dl'))
    assert len(files) >= 15
    assert any(f.endswith(os.path.join('models', 'trainer.py')) for f in files)
    problems = scan(files)
    assert not problems, problems


def test_ac09_only_backend_autodiff_and_differentiation_know_the_mode():
    """AC-09: outside ztlearn/backend/, ztlearn/autodiff/ and ztlearn/differentiation/ no file under ztlearn/ imports
    ztlearn.autodiff or refers to get_differentiation / set_differentiation."""
    allowed = [os.path.join(LIB, d) + os.sep for d in ('backend', 'autodiff', 'differentiation')]
    checked = [p for p in py_files(LIB) if not any(p.startswith(a) for a in allowed)]
    assert len(checked) >= 25
    problems = scan(checked)
    assert not problems, problems


def test_ac09_the_differentiation_package_exists():
    """AC-09: ztlearn/differentiation/ exists and holds code."""
    assert os.path.isfile(os.path.join(DIFF, '__init__.py'))
    assert len(py_files(DIFF)) >= 2


def defining_files(class_name):
    out = []
    for path in py_files(DIFF):
        if any(isinstance(n, ast.ClassDef) and n.name == class_name for n in ast.walk(parse(path))):
            out.append(path)
    return out


def test_ac09_the_file_defining_manual_engine_does_not_import_autodiff():
    """AC-09: the file that defines ManualEngine does not import ztlearn.autodiff."""
    files = defining_files('ManualEngine')
    assert len(files) == 1, files
    tree = parse(files[0])
    found = [r for r in autodiff_references(tree, files[0]) if r not in ('get_differentiation', 'set_differentiation')]
    assert not found, found


def test_ac09_tape_engine_is_defined_in_the_package():
    """AC-09: TapeEngine is defined under ztlearn/differentiation/."""
    assert len(defining_files('TapeEngine')) == 1


def test_ac09_differentiation_imports_no_numpy_and_names_no_torch():
    """AC-09: no file under ztlearn/differentiation/ imports numpy or contains the string torch."""
    files = py_files(DIFF)
    assert files
    for path in files:
        assert not numpy_imports(parse(path)), path
        with open(path, encoding = 'utf-8') as f:
            assert 'torch' not in f.read(), path


# ------------------------------------------------------------------ AC-13

def test_ac13_docs_page_describes_the_engines():
    """AC-13: docs/source/differentiation.rst mentions get_engine, ManualEngine, TapeEngine, gradients, release and
    auto_engine."""
    path = os.path.join(DOCS, 'source', 'differentiation.rst')
    with open(path, encoding = 'utf-8') as f:
        text = f.read()
    missing = [t for t in ('get_engine', 'ManualEngine', 'TapeEngine', 'gradients', 'release', 'auto_engine') if t not in text]
    assert not missing, missing


# ------------------------------------------------------------------ version (part of AC-12)

def test_ac12_version_is_unchanged():
    """AC-12: the version is well formed (the string is the dotted VERSION, VERSION is three ints) and at least 2.0.0; the exact release is checked by REL-001."""
    from ztlearn.__version__ import VERSION, __version__ as version_string
    assert len(VERSION) == 3 and all(type(part) is int for part in VERSION)
    assert version_string == '.'.join(map(str, VERSION))
    assert tuple(VERSION) >= (2, 0, 0)
