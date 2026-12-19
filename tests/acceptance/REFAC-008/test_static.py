# -*- coding: utf-8 -*-
"""REFAC-008 AC-19 (syntax-tree and text scan), the setup.py part of AC-22 and AC-23 (documentation)."""

import ast
import os
import re

import pytest

import t8common as common

LIB     = os.path.join(common.ROOT, 'ztlearn')
BACKEND = os.path.join(LIB, 'backend') + os.sep
DIFF    = os.path.join(LIB, 'differentiation')
DOCS    = os.path.join(common.ROOT, 'docs')


def py_files(folder):
    out = []
    for base, dirs, names in os.walk(folder):
        dirs[:] = [d for d in dirs if d != '__pycache__']
        out += [os.path.join(base, n) for n in names if n.endswith('.py')]
    return sorted(out)


def parse(path):
    with open(path, encoding = 'utf-8') as f:
        return ast.parse(f.read(), filename = path)


def outside_backend():
    return [p for p in py_files(LIB) if not p.startswith(BACKEND)]


def module_imports(tree, name):
    """ imports (any form, also importlib.import_module / __import__ with a literal) of the top-level module `name` """
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names if a.name.split('.')[0] == name]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or '').split('.')[0] == name:
            found.append(node.module)
        elif isinstance(node, ast.Call):
            f      = node.func
            called = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
            if called in ('__import__', 'import_module') and node.args and isinstance(node.args[0], ast.Constant) \
                    and isinstance(node.args[0].value, str) and node.args[0].value.split('.')[0] == name:
                found.append(node.args[0].value)
    return found


def named(tree, names):
    """ uses of identifiers, attributes, imported names or string constants equal to one of names """
    found = []
    for node in ast.walk(tree):
        values = []
        if isinstance(node, ast.Name):
            values.append(node.id)
        elif isinstance(node, ast.Attribute):
            values.append(node.attr)
        elif isinstance(node, ast.alias):
            values.append(node.name)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            values.append(node.value)
        found += [v for v in values if v in names]
    return found


def test_ac19_scanners_detect_what_they_look_for():
    """Guard: the scanners find imports, names and private attribute accesses in sample code."""
    sample = ast.parse("import torch\nfrom torch import nn\nimportlib.import_module('torch.autograd')\nB.get_backend()\n"
                       "from ztlearn import backend as bk\nbk._active_module\ngetattr(B, '_x')\n")
    assert len(module_imports(sample, 'torch')) == 3
    assert named(sample, {'get_backend'}) == ['get_backend']
    assert private_backend_accesses(sample)


def test_ac19_scan_covers_the_library():
    """Guard: the scan finds the library files, so an empty scan cannot pass."""
    files = outside_backend()
    assert len(files) >= 40
    assert any(f.endswith(os.path.join('dl', 'models', 'trainer.py')) for f in files)
    assert os.path.isfile(os.path.join(LIB, 'backend', 'torch_backend.py'))


def test_ac19_torch_is_imported_only_under_the_backend_package():
    """AC-19: no file outside ztlearn/backend/ imports torch (any form)."""
    found = {os.path.relpath(p, common.ROOT): module_imports(parse(p), 'torch') for p in outside_backend()}
    found = {k: v for k, v in found.items() if v}
    assert not found, found


def test_ac19_nothing_outside_the_backend_package_asks_which_backend_is_active():
    """AC-19: no file under ztlearn/ outside ztlearn/backend/ calls or names get_backend or set_backend."""
    found = {os.path.relpath(p, common.ROOT): named(parse(p), {'get_backend', 'set_backend'}) for p in outside_backend()}
    found = {k: v for k, v in found.items() if v}
    assert not found, found


def backend_aliases(tree):
    aliases = {'B'}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            aliases |= {a.asname or a.name for a in node.names if a.name == 'backend'}
        elif isinstance(node, ast.Import):
            aliases |= {a.asname for a in node.names if a.asname and a.name.endswith('backend')}
    return aliases


def private_backend_accesses(tree):
    aliases = backend_aliases(tree)
    found   = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr.startswith('_') and not node.attr.startswith('__') \
                and isinstance(node.value, ast.Name) and node.value.id in aliases:
            found.append(node.attr)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ('getattr', 'hasattr') and len(node.args) >= 2 \
                and isinstance(node.args[0], ast.Name) and node.args[0].id in aliases and isinstance(node.args[1], ast.Constant) \
                and isinstance(node.args[1].value, str) and node.args[1].value.startswith('_'):
            found.append(node.args[1].value)
    return found


def test_ac19_the_differentiation_package_does_not_name_torch_or_reach_into_the_backend():
    """AC-19: no file under ztlearn/differentiation/ contains the string torch or accesses an attribute of the backend package
    whose name starts with an underscore."""
    files = py_files(DIFF)
    assert len(files) >= 3
    for path in files:
        with open(path, encoding = 'utf-8') as f:
            assert 'torch' not in f.read(), path
        assert not private_backend_accesses(parse(path)), (path, private_backend_accesses(parse(path)))


def test_ac19_numpy_is_imported_only_where_refac_003_allows():
    """AC-19: numpy is not imported outside ztlearn/backend/, ztlearn/datasets/ and utils/plot_utils.py (the torch backend may)."""
    skip  = [os.path.join(LIB, 'datasets') + os.sep, os.path.join(LIB, 'utils', 'plot_utils.py')]
    files = [p for p in outside_backend() if not any(p.startswith(s) or p == s for s in skip)]
    assert len(files) >= 25
    found = {os.path.relpath(p, common.ROOT): module_imports(parse(p), 'numpy') for p in files}
    found = {k: v for k, v in found.items() if v}
    assert not found, found


def test_ac19_the_torch_engine_lives_under_the_backend_package():
    """FR-05 / 7: a second file under ztlearn/backend/ besides the torch backend holds the engine (it uses torch.autograd)."""
    texts = {p: open(p, encoding = 'utf-8').read() for p in py_files(LIB) if p.startswith(BACKEND)}
    assert any('autograd' in t for t in texts.values())
    assert [p for p in texts if p.endswith('torch_backend.py')]


# ------------------------------------------------------------------ AC-22 (setup.py)

def test_ac22_setup_declares_the_torch_extra_and_not_a_hard_requirement():
    """AC-22: setup.py declares extras_require with a 'torch' extra that lists torch; torch is not in install_requires."""
    tree  = parse(os.path.join(common.ROOT, 'setup.py'))
    extras = None
    required = None
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == 'extras_require':
            extras = ast.literal_eval(node.value)
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'REQUIRED' for t in node.targets):
            required = ast.literal_eval(node.value)
    assert extras is not None and 'torch' in extras and any(r.split('=')[0].split('<')[0].split('>')[0].strip() == 'torch' for r in extras['torch'])
    assert required is not None and not any(r.startswith('torch') for r in required)
    text = open(os.path.join(common.ROOT, 'setup.py'), encoding = 'utf-8').read()
    assert re.search(r'install_requires\s*=\s*REQUIRED', text)


# ------------------------------------------------------------------ AC-23

TERMS = ['ZTLEARN_BACKEND', 'torch', 'set_backend', 'optional', 'CPU', 'to_numpy', 'auto_engine', 'torch.autograd', 'tensor']


def test_ac23_docs_describe_the_torch_backend():
    """AC-23: docs/source/backend.rst (or a page linked from the index) mentions ZTLEARN_BACKEND, torch, set_backend, that it is
    optional, CPU only, that results are tensors and to_numpy converts, and auto_engine / torch.autograd."""
    path = os.path.join(DOCS, 'source', 'backend.rst')
    text = open(path, encoding = 'utf-8').read()
    missing = [t for t in TERMS if t.lower() not in text.lower()]
    if missing:
        index = ''.join(open(os.path.join(DOCS, n), encoding = 'utf-8').read() for n in ('index.rst',) if os.path.isfile(os.path.join(DOCS, n)))
        candidates = []
        for n in os.listdir(os.path.join(DOCS, 'source')):
            body = open(os.path.join(DOCS, 'source', n), encoding = 'utf-8').read() if n.endswith('.rst') else ''
            if all(t.lower() in body.lower() for t in TERMS) and (n[:-4] in index or n[:-4] in text):
                candidates.append(n)
        assert candidates, 'backend.rst lacks {} and no linked page has them all'.format(missing)


def test_ac20_version_is_unchanged():
    """AC-20: the version is well formed (the string is the dotted VERSION, VERSION is three ints) and at least 2.0.0; the exact release is checked by REL-001."""
    from ztlearn.__version__ import VERSION, __version__ as version_string
    assert len(VERSION) == 3 and all(type(part) is int for part in VERSION)
    assert version_string == '.'.join(map(str, VERSION))
    assert tuple(VERSION) >= (2, 0, 0)
