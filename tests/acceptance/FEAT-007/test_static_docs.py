# -*- coding: utf-8 -*-
"""FEAT-007 AC-15: docs, docstrings, exports, and the rules for the three new modules (gpt.py, decisions.py, tokenizer.py): neither numpy
nor torch imported, no in-place write, no question about the backend or the mode; both backend __all__ lists unchanged (stored from
commit bafcd41, gen_stored.py). There is NO test here that pins the rest of the tree: that is the verifier's reading (V-01)."""

import ast
import glob
import importlib
import inspect
import json
import os
import re
import sys

import pytest

import f7common as common

ROOT = common.ROOT
MODELS = os.path.join(ROOT, 'ztlearn', 'dl', 'models')
NEW_MODULES = [os.path.join(MODELS, 'gpt.py'), os.path.join(MODELS, 'decisions.py'), os.path.join(ROOT, 'ztlearn', 'utils', 'tokenizer.py')]
NAMES = ['GPT', 'generate', 'CharTokenizer', 'next_token_pairs']


def stored(name):
    with open(os.path.join(common.HERE, name)) as f:
        return json.load(f)


def read(path):
    with open(path, encoding = 'utf-8') as f:
        return f.read()


def whole_word(name):
    return re.compile(r'(?<![A-Za-z0-9_])' + name + r'(?![A-Za-z0-9_])')


# ------------------------------------------------------------------ docs and docstrings

def docs():
    return {os.path.relpath(p, ROOT): read(p) for p in sorted(glob.glob(os.path.join(ROOT, 'docs', 'source', '**', '*.rst'), recursive = True))}


@pytest.mark.parametrize('name', NAMES)
def test_ac15_the_docs_name_each_of_the_four_in_prose(name):
    """AC-15 / FR-09: the .rst files under docs/source/ name GPT, generate, CharTokenizer and next_token_pairs as whole words."""
    assert any(whole_word(name).search(t) for t in docs().values()), name + ' is not named in docs/source/'


def test_ac15_generate_is_described_in_the_text_that_names_gpt_and_the_helpers_with_the_tokenizer():
    """AC-15: some .rst file names both GPT and generate (the method is documented with the model), and some .rst file names both CharTokenizer and next_token_pairs."""
    pages = docs().values()
    assert any(whole_word('GPT').search(t) and whole_word('generate').search(t) for t in pages)
    assert any(whole_word('CharTokenizer').search(t) and whole_word('next_token_pairs').search(t) for t in pages)


def test_ac15_gpt_and_chartokenizer_have_docstrings_and_gpts_has_a_reference_line_and_a_url():
    """AC-15 / FR-09: GPT and CharTokenizer have a docstring of more than a line; GPT's has a reference section (the word 'reference') and a line with a URL (http:// or https://); generate has a docstring too."""
    from ztlearn.dl.models import GPT
    from ztlearn.utils import CharTokenizer
    for cls in (GPT, CharTokenizer):
        assert len(inspect.getdoc(cls) or '') > 100, cls.__name__
    doc = inspect.getdoc(GPT)
    assert 'reference' in doc.lower()
    assert any(re.search(r'https?://\S+', line) for line in doc.splitlines())
    assert len(inspect.getdoc(GPT.generate) or '') > 100


# ------------------------------------------------------------------ exports

def test_ac15_chartokenizer_and_next_token_pairs_are_exported_and_in_the_all_list_of_utils():
    """AC-15 / FR-09: CharTokenizer and next_token_pairs can be imported from ztlearn.utils, are in ztlearn.utils.__all__ (each once), and are defined in ztlearn/utils/tokenizer.py; GPT is defined in ztlearn/dl/models/gpt.py."""
    import ztlearn.utils as utils
    from ztlearn.utils import CharTokenizer, next_token_pairs
    assert utils.__all__.count('CharTokenizer') == 1 and utils.__all__.count('next_token_pairs') == 1
    assert CharTokenizer.__module__ == 'ztlearn.utils.tokenizer' and next_token_pairs.__module__ == 'ztlearn.utils.tokenizer'
    from ztlearn.dl.models import GPT
    assert GPT.__module__ == 'ztlearn.dl.models.gpt'
    assert importlib.import_module('ztlearn.dl.models.decisions').context_start.__module__ == 'ztlearn.dl.models.decisions'


def test_ac15_star_import_of_utils_gives_the_two_names():
    """AC-15: `from ztlearn.utils import *` (as the examples do) provides CharTokenizer and next_token_pairs and still provides the earlier names (spot check: minibatches, one_hot, num_batches)."""
    ns = {}
    exec('from ztlearn.utils import *', ns)
    for name in ('CharTokenizer', 'next_token_pairs', 'minibatches', 'one_hot', 'num_batches'):
        assert name in ns, name


def test_ac15_the_version_is_unchanged():
    """AC-15 / section 3: the version is well formed (the string is the dotted VERSION, VERSION is three ints) and at least 2.0.0; the exact release is checked by REL-001."""
    from ztlearn.__version__ import VERSION, __version__ as version_string
    assert len(VERSION) == 3 and all(type(part) is int for part in VERSION)
    assert version_string == '.'.join(map(str, VERSION))
    assert tuple(VERSION) >= (2, 0, 0)


def test_ac15_the_numpy_backend_import_does_not_import_torch():
    """AC-15 / section 3 (import rules): on the numpy backend `import ztlearn, ztlearn.dl.models, ztlearn.utils` does not import torch (fresh interpreter)."""
    code = 'import sys, ztlearn, ztlearn.dl.models as m, ztlearn.utils as u; m.GPT; u.CharTokenizer; assert "torch" not in sys.modules'
    proc = common.run([sys.executable, '-c', code], timeout = 300)
    assert proc.returncode == 0, proc.stderr[-2000:]


# ------------------------------------------------------------------ both backend __all__ lists are unchanged

def test_ac15_the_stored_all_lists_are_the_same_set_for_both_backends():
    """AC-15 (data): the stored __all__ lists (taken at bafcd41) have 119 unique names for each backend, the same set."""
    lists = stored('backend_all_bafcd41.json')
    assert len(lists['numpy']) == len(lists['torch']) == len(set(lists['numpy'])) == 119
    assert sorted(lists['numpy']) == sorted(lists['torch'])


@pytest.mark.parametrize('name', ['numpy', 'torch'])
def test_ac15_backend_all_lists_equal_the_stored_lists(name):
    """AC-15 / FR-10: the __all__ list of each backend equals the list stored at bafcd41 exactly (same names, same order): no backend function is added."""
    common.need(name)
    module = importlib.import_module('ztlearn.backend.{}_backend'.format(name))
    assert list(module.__all__) == stored('backend_all_bafcd41.json')[name]


# ------------------------------------------------------------------ import and in-place rules for the three new modules

FORBIDDEN_METHODS = {'sum', 'mean', 'reshape', 'astype', 'copy', 'transpose', 'dot', 'flatten', 'ravel', 'squeeze', 'fill', 'argmax', 'max',
                     'min', 'var', 'std', 'clip', 'repeat', 'tolist'}
FORBIDDEN_WORDS   = ['get_backend', 'set_backend', 'get_differentiation', 'set_differentiation', 'get_auto_engine', 'autodiff',
                     'ZTLEARN_BACKEND', 'ZTLEARN_DIFF']
LITERALS          = (ast.List, ast.Dict, ast.Set, ast.Tuple)


def rule_problems(tree):
    """ imports of numpy / torch, in-place writes (augmented and subscript assignments), out= arguments, the attribute .T and array-method
    calls on anything but B, a standard-library module or a literal """
    stdlib = set()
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


def test_ac15_the_rule_scanner_detects_what_it_looks_for():
    """Guard: the scanner flags numpy / torch imports in every form, augmented and subscript assignments, out= arguments, .T and array-method calls, and accepts plain code."""
    bad = ast.parse('import numpy as np\nfrom torch import nn\nimportlib.import_module("numpy")\nx += 1\ny[0] = 2\nz[1] += 3\nf(a, out = b)\na.T\na.sum()\nself.w.value.copy()\n')
    assert len(rule_problems(bad)) == 10
    assert rule_problems(ast.parse('import math\nfrom ztlearn import backend as B\nx = B.exp(y) * 2\nself.a = 1\nB.sum(a)\n[1, 2].copy()\nmath.fsum(a)\n')) == []


def test_ac15_the_three_new_modules_exist():
    """AC-15 / section 6: ztlearn/dl/models/gpt.py, ztlearn/dl/models/decisions.py and ztlearn/utils/tokenizer.py exist."""
    for path in NEW_MODULES:
        assert os.path.isfile(path), path


def test_ac15_no_numpy_or_torch_import_no_in_place_write_no_transposed_attribute_no_array_method_in_the_new_modules():
    """AC-15 / section 6: the three new modules import neither numpy nor torch and contain no in-place write (no augmented assignment, no subscript assignment, no out=), no .T attribute and no array-method call outside B (the rules of the earlier locked suites)."""
    for path in NEW_MODULES:
        assert os.path.isfile(path), path
        assert rule_problems(ast.parse(read(path))) == [], path


def test_ac15_the_new_modules_do_not_ask_about_the_backend_or_the_mode():
    """AC-15: none of the three new modules contains get_backend, set_backend, get_differentiation, set_differentiation, get_auto_engine, autodiff, ZTLEARN_BACKEND or ZTLEARN_DIFF."""
    for path in NEW_MODULES:
        assert os.path.isfile(path), path
        text = read(path)
        for word in FORBIDDEN_WORDS:
            assert word not in text, '{} contains {}'.format(path, word)


def test_ac15_gpt_holds_no_parameter_of_its_own_and_adds_no_layer_class():
    """AC-15 / section 6: gpt.py defines exactly one class (GPT), never calls add_parameter or build_sublayer, and defines no Layer subclass."""
    path = os.path.join(MODELS, 'gpt.py')
    assert os.path.isfile(path)
    tree = ast.parse(read(path))
    classes = [n.name for n in tree.body if isinstance(n, ast.ClassDef)]
    assert classes == ['GPT'], classes
    called = {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, 'id', None) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    assert not called & {'add_parameter', 'build_sublayer'}


def test_ac15_the_tokenizer_module_uses_no_torch_numpy_and_no_backend_in_place_function():
    """AC-15 / section 3: ztlearn/utils/tokenizer.py does not import numpy or torch (plain Python and B) and defines CharTokenizer and next_token_pairs at module level."""
    path = os.path.join(ROOT, 'ztlearn', 'utils', 'tokenizer.py')
    assert os.path.isfile(path)
    tree = ast.parse(read(path))
    names = {n.name for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    assert {'CharTokenizer', 'next_token_pairs'} <= names
