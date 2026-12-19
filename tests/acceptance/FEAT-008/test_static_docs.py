# -*- coding: utf-8 -*-
"""FEAT-008 AC-09: static checks of the example and of tokenizer.py, the docs, the backend __all__ lists (stored from commit 88a3e4a,
gen_stored.py) and the three existing Shakespeare examples (stored digests). There is NO test here that pins the rest of the tree or says
no other file changed: that is the verifier's reading (V-02)."""

import ast
import glob
import hashlib
import importlib
import json
import os
import re
import sys

import pytest

import f8common as common

ROOT      = common.ROOT
TOKENIZER = os.path.join(ROOT, 'ztlearn', 'utils', 'tokenizer.py')
EXAMPLE   = common.EXAMPLE
STDLIB    = set(sys.stdlib_module_names)


def stored(name):
    with open(os.path.join(common.HERE, name)) as f:
        return json.load(f)


def read(path):
    with open(path, encoding = 'utf-8') as f:
        return f.read()


def whole_word(name):
    return re.compile(r'(?<![A-Za-z0-9_])' + name + r'(?![A-Za-z0-9_])')


def docs():
    return {os.path.relpath(p, ROOT): read(p) for p in sorted(glob.glob(os.path.join(ROOT, 'docs', 'source', '**', '*.rst'), recursive = True))}


# ------------------------------------------------------------------ the example: imports, files, plotting

def imported_modules(tree):
    mods = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods += [(a.name, node.lineno) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods.append(('.' * node.level + (node.module or ''), node.lineno))
        elif isinstance(node, ast.Call):
            f = node.func
            called = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
            if called in ('__import__', 'import_module') and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                mods.append((node.args[0].value, node.lineno))
    return mods


def import_problems(tree):
    return [(m, line) for m, line in imported_modules(tree) if m.startswith('.') or (m.split('.')[0] != 'ztlearn' and m.split('.')[0] not in STDLIB)]


def write_open_problems(tree):
    """ open()/io.open()/.open() with a mode that writes, write_text / write_bytes, savefig, plot_*, show(), np.save-like calls """
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f    = node.func
        name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
        if name == 'open':
            mode = None
            if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                mode = node.args[1].value
            if isinstance(f, ast.Attribute) and f.attr == 'open' and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str) and len(node.args) == 1:
                mode = mode or None
            for k in node.keywords:
                if k.arg == 'mode':
                    mode = k.value.value if isinstance(k.value, ast.Constant) else '?'
            if mode == '?' or (isinstance(mode, str) and set(mode) & set('wax+')):
                found.append(('open for writing', node.lineno))
        if name in ('write_text', 'write_bytes', 'savefig', 'show', 'save', 'savez', 'savetxt', 'save_weights', 'save_arrays', 'dump') or (name or '').startswith('plot_'):
            found.append((name, node.lineno))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and any(a.name.startswith('plot_') for a in node.names):
            found.append(('import of a plot function', node.lineno))
    return found


def test_ac09_the_checkers_detect_what_they_look_for():
    """Guard: the scanners flag non-ztlearn imports, relative imports, writing opens and plotting calls, and accept plain code."""
    bad = ast.parse('import numpy\nfrom . import x\nimport matplotlib.pyplot as plt\nopen("a", "w")\nopen("a", mode = "a")\nplt.savefig("x")\nplot_metric(1)\nplt.show()\nopen("b", "r+")\n')
    assert len(import_problems(bad)) == 3 and len(write_open_problems(bad)) == 6
    good = ast.parse('import argparse, math, sys\nfrom ztlearn import backend as B\nfrom ztlearn.utils import perplexity\nopen("a")\nopen("a", "r")\nopen("a", encoding = "utf-8")\n')
    assert import_problems(good) == [] and write_open_problems(good) == []


def test_ac09_the_example_exists_and_parses():
    """AC-09: examples/text/shakespeare/shakespeare_gpt.py exists and is valid Python."""
    assert os.path.isfile(EXAMPLE)
    ast.parse(read(EXAMPLE))


def test_ac09_the_example_imports_only_ztlearn_and_the_standard_library():
    """AC-09 / section 3: every import of the example (also __import__ / import_module with a constant) is ztlearn or a standard-library module: no numpy, torch, matplotlib or relative import."""
    assert os.path.isfile(EXAMPLE)
    tree = ast.parse(read(EXAMPLE))
    assert imported_modules(tree)
    assert import_problems(tree) == []


def test_ac09_the_example_opens_no_file_for_writing_and_calls_no_plotting_or_saving_function():
    """AC-09 / FR-05: no open() with a mode containing w, a, x or +, no write_text / write_bytes, no savefig, plot_* or show() call, no save call."""
    assert os.path.isfile(EXAMPLE)
    assert write_open_problems(ast.parse(read(EXAMPLE))) == []


def test_ac09_the_example_does_not_choose_the_backend_or_the_mode():
    """AC-09 / section 6: the example contains neither set_backend, set_differentiation, ZTLEARN_BACKEND nor ZTLEARN_DIFF, and does not write os.environ."""
    assert os.path.isfile(EXAMPLE)
    text = read(EXAMPLE)
    for word in ('set_backend', 'set_differentiation', 'ZTLEARN_BACKEND', 'ZTLEARN_DIFF', 'environ', 'putenv'):
        assert word not in text, word


def test_ac09_the_only_directory_the_example_reads_is_ztlearn_datasets_text():
    """AC-09 / FR-05 / section 6: the path constants of the example point to ztlearn/datasets/text/ (as one string, or as the separate pieces 'ztlearn', 'datasets', 'text'), and no string constant names another folder of ztlearn/datasets/ or a http(s) address; no listdir / glob / urlopen / urlretrieve / maybe_download call."""
    assert os.path.isfile(EXAMPLE)
    tree = ast.parse(read(EXAMPLE))
    consts = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    one_string = [c for c in consts if 'ztlearn/datasets/text' in c.replace('\\', '/')]
    pieces     = {'ztlearn', 'datasets', 'text'} <= set(consts)
    assert one_string or pieces, 'no path to ztlearn/datasets/text/ found'
    for c in consts:
        norm = c.replace('\\', '/')
        if 'datasets/' in norm:
            assert 'datasets/text' in norm, c
        assert not re.search(r'https?://', c), c
    called = {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, 'id', None) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    assert not called & {'listdir', 'scandir', 'glob', 'iglob', 'walk', 'urlopen', 'urlretrieve', 'maybe_download', 'fetch_tinyshakespeare', 'system', 'Popen', 'run'}, called


# ------------------------------------------------------------------ tokenizer.py: the rules

FORBIDDEN_METHODS = {'sum', 'mean', 'reshape', 'astype', 'copy', 'transpose', 'dot', 'flatten', 'ravel', 'squeeze', 'fill', 'argmax', 'max',
                     'min', 'var', 'std', 'clip', 'repeat', 'tolist'}
FORBIDDEN_WORDS   = ['get_backend', 'set_backend', 'get_differentiation', 'set_differentiation', 'get_auto_engine', 'autodiff',
                     'ZTLEARN_BACKEND', 'ZTLEARN_DIFF']
LITERALS          = (ast.List, ast.Dict, ast.Set, ast.Tuple)


def rule_problems(tree):
    """ imports of numpy / torch, in-place writes, out= arguments, .T and array-method calls on anything but B, a standard-library module or a literal """
    stdlib = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            stdlib |= {(a.asname or a.name).split('.')[0] for a in node.names if a.name.split('.')[0] in STDLIB}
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


def test_ac09_the_rule_scanner_detects_what_it_looks_for():
    """Guard: the scanner flags numpy / torch imports in every form, augmented and subscript assignments, out= arguments, .T and array-method calls, and accepts plain code."""
    bad = ast.parse('import numpy as np\nfrom torch import nn\nimportlib.import_module("numpy")\nx += 1\ny[0] = 2\nz[1] += 3\nf(a, out = b)\na.T\na.sum()\nself.w.value.copy()\n')
    assert len(rule_problems(bad)) == 10
    assert rule_problems(ast.parse('import math\nfrom ztlearn import backend as B\nx = B.exp(y) * 2\nself.a = 1\nB.sum(a)\n[1, 2].copy()\nmath.fsum(a)\n')) == []


def test_ac09_tokenizer_still_defines_the_two_names_and_perplexity_and_follows_the_rules():
    """AC-09 / section 3 / section 6: tokenizer.py defines CharTokenizer, next_token_pairs and perplexity at module level; imports neither numpy nor torch; has no in-place write, no out=, no .T, no array-method call outside B / the standard library; does not ask about the backend or the mode; imports math (plain Python math.exp)."""
    assert os.path.isfile(TOKENIZER)
    text = read(TOKENIZER)
    tree = ast.parse(text)
    names = {n.name for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    assert {'CharTokenizer', 'next_token_pairs', 'perplexity'} <= names, names
    assert rule_problems(tree) == []
    for word in FORBIDDEN_WORDS:
        assert word not in text, word
    assert any(m.split('.')[0] == 'math' for m, _ in imported_modules(tree))


# ------------------------------------------------------------------ docs

def test_ac09_the_docs_name_perplexity_and_the_example_file():
    """AC-09 / FR-06: .rst files under docs/source/ name perplexity (a whole word) and the file shakespeare_gpt.py."""
    pages = docs()
    assert any(whole_word('perplexity').search(t) for t in pages.values()), 'perplexity is not named in docs/source/'
    assert any('shakespeare_gpt.py' in t for t in pages.values()), 'shakespeare_gpt.py is not named in docs/source/'


def test_ac09_the_docs_explain_the_loss_per_token():
    """AC-09 / FR-06: some .rst file under docs/source/ that names perplexity also explains the loss per token (the words 'per token' or 'per-token', and that the reported loss is summed over the positions / divided by the length)."""
    ok = False
    for text in docs().values():
        if whole_word('perplexity').search(text) and re.search(r'per[ -]token', text, re.I) and re.search(r'(summed|sum|sums)\b', text, re.I) and re.search(r'divid|length', text, re.I):
            ok = True
    assert ok, 'no page explains per-token loss together with perplexity'


# ------------------------------------------------------------------ backends and the existing examples are unchanged

def test_ac09_the_stored_all_lists_are_the_same_set_for_both_backends():
    """AC-09 (data): the stored __all__ lists (taken at 88a3e4a) have 119 unique names for each backend, the same set."""
    lists = stored('backend_all_88a3e4a.json')
    assert len(lists['numpy']) == len(lists['torch']) == len(set(lists['numpy'])) == 119
    assert sorted(lists['numpy']) == sorted(lists['torch'])


@pytest.mark.parametrize('name', ['numpy', 'torch'])
def test_ac09_backend_all_lists_equal_the_stored_lists(name):
    """AC-09 / FR-07: the __all__ list of each backend equals the list stored at 88a3e4a exactly (same names, same order): no backend function is added."""
    if name == 'torch':
        pytest.importorskip('torch')
    module = importlib.import_module('ztlearn.backend.{}_backend'.format(name))
    assert list(module.__all__) == stored('backend_all_88a3e4a.json')[name]


@pytest.mark.parametrize('path', sorted(stored('examples_88a3e4a.json')))
def test_ac09_the_existing_shakespeare_examples_are_unchanged(path):
    """AC-09 / section 6: the three existing Shakespeare examples (rnn, gru, lstm) have the sha256 stored from 88a3e4a."""
    with open(os.path.join(ROOT, path), 'rb') as f:
        assert hashlib.sha256(f.read()).hexdigest() == stored('examples_88a3e4a.json')[path]


def test_ac09_the_version_is_unchanged():
    """AC-09 / section 3: the version is well formed (the string is the dotted VERSION, VERSION is three ints) and at least 2.0.0; the exact release is checked by REL-001."""
    from ztlearn.__version__ import VERSION, __version__ as version_string
    assert len(VERSION) == 3 and all(type(part) is int for part in VERSION)
    assert version_string == '.'.join(map(str, VERSION))
    assert tuple(VERSION) >= (2, 0, 0)


def test_ac09_the_numpy_backend_import_of_utils_does_not_import_torch():
    """AC-09 / section 3: on the numpy backend `import ztlearn.utils` and `from ztlearn.utils import perplexity` do not import torch (fresh interpreter)."""
    import subprocess
    code = 'import sys; from ztlearn.utils import perplexity; assert "torch" not in sys.modules'
    env  = {k: v for k, v in os.environ.items() if k not in ('ZTLEARN_BACKEND', 'ZTLEARN_DIFF')}
    env['PYTHONPATH'] = ROOT
    proc = subprocess.run([sys.executable, '-c', code], capture_output = True, text = True, env = env, cwd = ROOT, timeout = 300)
    assert proc.returncode == 0, proc.stderr[-2000:]
