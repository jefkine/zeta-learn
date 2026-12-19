# -*- coding: utf-8 -*-
"""FEAT-013 AC-11: static rules for the changed library files (functions.py, multihead.py, positional.py, gpt.py), the results of the nine functions
that attention/functions.py had at 60c0b41 (stored values, so that the implementer may add functions or an optional argument but not change a
result), gpt.py still calling context_start and top_k_count without defining them, decisions.py unchanged (sha256 stored from 60c0b41), the docs
and the docstring of generate, the backend __all__ lists. There is NO test here that pins a file of the tree by digest except decisions.py (which
the spec says is unchanged), says that no other file changed (that is the verifier's reading, V-02), or fails because a later task adds further
arguments or functions. The scanners are those of FEAT-012 test_static_docs.py."""

import ast
import glob
import importlib
import inspect
import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest

import f13common as common

ROOT      = common.ROOT
LAYERS    = os.path.join(ROOT, 'ztlearn', 'dl', 'layers')
FUNCTIONS = os.path.join(LAYERS, 'attention', 'functions.py')
MULTIHEAD = os.path.join(LAYERS, 'attention', 'multihead.py')
POSITIONAL = os.path.join(LAYERS, 'transformer', 'positional.py')
GPT_PY    = os.path.join(ROOT, 'ztlearn', 'dl', 'models', 'gpt.py')
DECISIONS = os.path.join(ROOT, 'ztlearn', 'dl', 'models', 'decisions.py')
STDLIB    = common.STDLIB


def stored(name):
    with open(os.path.join(common.HERE, name)) as f:
        return json.load(f)


read = common.read
whole_word = common.whole_word


def docs():
    return {os.path.relpath(p, ROOT): read(p) for p in sorted(glob.glob(os.path.join(ROOT, 'docs', 'source', '**', '*.rst'), recursive = True))}


# ------------------------------------------------------------------ the scanner (the rules of FEAT-007 AC-15, as in FEAT-012 AC-12)

FORBIDDEN_METHODS = {'sum', 'mean', 'reshape', 'astype', 'copy', 'transpose', 'dot', 'flatten', 'ravel', 'squeeze', 'fill', 'argmax', 'max',
                     'min', 'var', 'std', 'clip', 'repeat', 'tolist'}
FORBIDDEN_WORDS   = ['get_backend', 'set_backend', 'get_differentiation', 'set_differentiation', 'get_auto_engine', 'autodiff',
                     'ZTLEARN_BACKEND', 'ZTLEARN_DIFF']
LITERALS          = (ast.List, ast.Dict, ast.Set, ast.Tuple)


def rule_problems(tree):
    """ imports of numpy / torch, in-place writes (augmented assignment of any kind, subscript assignment), out= arguments, .T and array-method
    calls on anything but B, a standard-library module or a literal """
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


def test_ac11_the_scanner_detects_what_it_looks_for():
    """AC-11 (control of the scanner): it flags numpy / torch imports in every form, augmented and subscript assignments, out= arguments, .T
    and array-method calls, and accepts plain code (the assignment of a new value to an attribute, B calls)."""
    bad = ast.parse('import numpy as np\nfrom torch import nn\nimportlib.import_module("numpy")\nx += 1\ny[0] = 2\nz[1] += 3\nf(a, out = b)\na.T\na.sum()\nself.w.value.copy()\n')
    assert len(rule_problems(bad)) == 10
    assert rule_problems(ast.parse('import math\nfrom ztlearn import backend as B\nx = B.exp(y) * 2\nself.a = self.a + 1\nB.sum(a)\n[1, 2].copy()\nmath.fsum(a)\n')) == []


@pytest.mark.parametrize('path', [FUNCTIONS, MULTIHEAD, POSITIONAL, GPT_PY], ids = ['functions.py', 'multihead.py', 'positional.py', 'gpt.py'])
def test_ac11_the_changed_files_follow_the_rules_and_do_not_ask_about_the_backend_or_the_mode(path):
    """AC-11 / sections 3 and 6: the file imports neither numpy nor torch, has no in-place write (no augmented assignment of any kind, so
    `self.cached_length = self.cached_length + t` and not `+= t`; no subscript assignment; no out=), no .T attribute, no array-method call
    outside B, a standard-library module or a literal, and contains none of get_backend, set_backend, get_differentiation,
    set_differentiation, get_auto_engine, autodiff, ZTLEARN_BACKEND, ZTLEARN_DIFF. gpt.py also contains none of 'pytest', 'acceptance',
    'FEAT-0' (the rule of tests/verification/FEAT-007: no test-input special casing)."""
    assert os.path.isfile(path)
    text = read(path)
    assert rule_problems(ast.parse(text)) == []
    for word in FORBIDDEN_WORDS + (['pytest', 'acceptance', 'FEAT-0'] if path == GPT_PY else []):
        assert word not in text, word


# ------------------------------------------------------------------ the functions of attention/functions.py at 60c0b41

def test_ac11_the_functions_that_existed_at_60c0b41_give_the_same_results_for_their_existing_calls():
    """AC-11 / FR-08: swap_last_axes, causal_mask, masked_softmax (without and with a mask), attend (without and with a mask),
    attend_backward, scale_of, rotary_tables, rotate_pairs and rotate_pairs_back called as they were at 60c0b41 (the stored calls: the same
    arguments in the same order; no new argument is given) give the stored results (numpy, float64) within 1e-12. New functions and optional
    arguments with defaults that leave these calls unchanged are not looked at."""
    from ztlearn import backend as B
    from ztlearn.dl.layers.attention import functions as F
    want = stored('functions_60c0b41.json')
    common.setup('numpy', 'manual', 'float64')

    def a(shape, phase, scale = 1.0):
        return B.asarray(common.formula_input(shape, phase, scale), dtype = 'float64')

    q, k, v = a((2, 2, 4, 4), 0.2), a((2, 2, 4, 4), 1.3), a((2, 2, 4, 4), 2.1)
    gr, s   = a((2, 2, 4, 4), 0.9), a((2, 2, 4, 4), 0.5, 2.0)
    m       = F.causal_mask(4, 'float64')
    swp     = a((2, 3, 4), 0.7)
    out_plain, w_plain = F.attend(q, k, v)
    out_mask, w_mask   = F.attend(q, k, v, m)
    cos, sin = F.rotary_tables(6, 4, 'float64')
    x5 = a((2, 2, 5, 4), 0.4)
    dq, dk, dv = F.attend_backward(gr, q, k, v, w_mask)
    got = {
        'swap_last_axes'     : {'input': swp, 'result': F.swap_last_axes(swp)},
        'causal_mask'        : {'result': m},
        'masked_softmax_none': {'input': s, 'result': F.masked_softmax(s)},
        'masked_softmax_mask': {'input': s, 'result': F.masked_softmax(s, m)},
        'attend_none'        : {'output': out_plain, 'weights': w_plain},
        'attend_mask'        : {'output': out_mask, 'weights': w_mask},
        'attend_backward'    : {'query': dq, 'key': dk, 'value': dv},
        'rotary_tables'      : {'cos': cos, 'sin': sin},
        'rotate_pairs'       : {'result': F.rotate_pairs(x5, cos[:5], sin[:5])},
        'rotate_pairs_back'  : {'result': F.rotate_pairs_back(x5, cos[:5], sin[:5])},
    }
    assert sorted(want) == sorted(list(got) + ['scale_of', 'causal_mask_float32_dtype'])
    for name, entry in got.items():
        assert sorted(entry) == sorted(want[name]), name
        for key, value in entry.items():
            common.assert_close(value, np.array(want[name][key]), 1e-12, '{}[{}]'.format(name, key))
    assert abs(F.scale_of(q) - want['scale_of']['result']) <= 1e-15 and type(F.scale_of(q)) is float
    assert common.to_np(F.causal_mask(3, 'float32')).dtype.name == want['causal_mask_float32_dtype']['result']


def test_ac11_the_nine_functions_are_still_defined_at_the_top_level_of_functions_py():
    """AC-11 / section 6: functions.py still defines swap_last_axes, causal_mask, masked_softmax, attend, attend_backward, scale_of,
    rotary_tables, rotate_pairs and rotate_pairs_back as top-level functions (new functions may be added)."""
    names = {n.name for n in ast.parse(read(FUNCTIONS)).body if isinstance(n, ast.FunctionDef)}
    assert {'swap_last_axes', 'causal_mask', 'masked_softmax', 'attend', 'attend_backward', 'scale_of', 'rotary_tables', 'rotate_pairs',
            'rotate_pairs_back'} <= names


# ------------------------------------------------------------------ gpt.py and decisions.py

def test_ac11_gpt_py_calls_context_start_and_top_k_count_and_defines_neither():
    """AC-11 / section 6: gpt.py calls context_start and top_k_count (a call whose function is that name, bare or as an attribute), defines
    no function and no variable of those names, and defines exactly one class (GPT) that adds no layer parameters (no add_parameter or
    build_sublayer call)."""
    tree = ast.parse(read(GPT_PY))
    called = {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, 'id', None) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    assert {'context_start', 'top_k_count'} <= called
    defined = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    assigned = {t.id for n in ast.walk(tree) if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    assert not (defined | assigned) & {'context_start', 'top_k_count'}
    assert [n.name for n in tree.body if isinstance(n, ast.ClassDef)] == ['GPT']
    assert not called & {'add_parameter', 'build_sublayer'}


def test_ac11_decisions_py_is_unchanged():
    """AC-11 / section 6: ztlearn/dl/models/decisions.py has the sha256 it has at 60c0b41 (no decision function is added or changed: the one
    decision of the task, whether the sequence still fits, is the existing context_start)."""
    import hashlib
    want = stored('decisions_60c0b41.json')
    assert want['path'] == 'ztlearn/dl/models/decisions.py' and len(want['sha256']) == 64
    with open(DECISIONS, 'rb') as f:
        assert hashlib.sha256(f.read()).hexdigest() == want['sha256']


def test_ac11_the_docstring_of_generate_describes_use_cache_and_the_sliding_window():
    """AC-11 / FR-07: the docstring of GPT.generate names use_cache (whole word), says what it does with the cache and the window (it
    contains 'cache', 'window' or 'slide', and max_length), and still describes temperature and top_k."""
    from ztlearn.dl.models import GPT
    doc = inspect.getdoc(GPT.generate)
    low = doc.lower()
    assert whole_word('use_cache').search(doc)
    assert 'cache' in low and ('window' in low or 'slide' in low or 'slides' in low) and 'max_length' in doc
    assert whole_word('temperature').search(doc) and whole_word('top_k').search(doc)


def test_ac11_the_gpt_docstring_keeps_its_references_and_its_table():
    """AC-11 / FR-07: the docstring of GPT still has a reference section with a URL and its table of layers (TransformerBlock) and keeps
    the words of the earlier tasks (positional, 'rotary', tie_weights, num_experts, expert_top_k)."""
    from ztlearn.dl.models import GPT
    doc = inspect.getdoc(GPT)
    assert 'reference' in doc.lower() and any(re.search(r'https?://\S+', l) for l in doc.splitlines())
    for word in ('TransformerBlock', 'positional', 'tie_weights', 'num_experts', 'expert_top_k'):
        assert whole_word(word).search(doc), word
    assert "'rotary'" in doc


@pytest.mark.parametrize('name', ['MultiHeadAttention', 'PositionalEmbedding', 'PositionalEncoding'])
def test_ac11_the_layer_docstrings_still_have_their_references(name):
    """AC-11 / FR-07: the docstrings of the three layers keep a references section with a URL (and, for the attention layer, the
    description of rotary of FEAT-012)."""
    from ztlearn.dl import layers
    doc = inspect.getdoc(getattr(layers, name))
    assert any(re.search(r'https?://\S+', l) for l in doc.splitlines())
    if name == 'MultiHeadAttention':
        assert whole_word('rotary').search(doc) and '10000' in doc


def test_ac11_importing_and_generating_with_the_cache_on_numpy_does_not_import_torch():
    """AC-11 / import rules: on the numpy backend `import ztlearn`, building a GPT and generate(..., use_cache = True) do not import torch
    (fresh interpreter)."""
    code = ('import sys, ztlearn, ztlearn.dl.models as m; g = m.GPT(5, 6, 4, 1, 2, positional = "rotary"); '
            'out = g.generate([1, 2, 3], 5, temperature = 0, use_cache = True); assert out.shape == (8,); assert "torch" not in sys.modules')
    proc = common.run([sys.executable, '-c', code], timeout = 300)
    assert proc.returncode == 0, proc.stderr[-2000:]


def test_ac11_the_version_is_unchanged():
    """AC-11 / section 3: the version is well formed (the string is the dotted VERSION, VERSION is three ints) and at least 2.0.0; the exact release is checked by REL-001."""
    from ztlearn.__version__ import VERSION, __version__ as version_string
    assert len(VERSION) == 3 and all(type(part) is int for part in VERSION)
    assert version_string == '.'.join(map(str, VERSION))
    assert tuple(VERSION) >= (2, 0, 0)


# ------------------------------------------------------------------ backends

def test_ac11_the_stored_all_lists_are_the_same_set_for_both_backends():
    """AC-11 (data): the stored __all__ lists (taken at 60c0b41) have 119 unique names for each backend, the same set."""
    lists = stored('backend_all_60c0b41.json')
    assert len(lists['numpy']) == len(lists['torch']) == len(set(lists['numpy'])) == 119
    assert sorted(lists['numpy']) == sorted(lists['torch'])


@pytest.mark.parametrize('name', ['numpy', 'torch'])
def test_ac11_backend_all_lists_equal_the_stored_lists(name):
    """AC-11 / FR-08: the __all__ list of each backend equals the list stored at 60c0b41 exactly (same names, same order): no backend
    function is added (the cache grows with B.concatenate, which exists)."""
    common.need(name)
    module = importlib.import_module('ztlearn.backend.{}_backend'.format(name))
    assert list(module.__all__) == stored('backend_all_60c0b41.json')[name]


# ------------------------------------------------------------------ docs

@pytest.mark.parametrize('word', ['use_cache', 'start_cache', 'stop_cache', 'cached_length'])
def test_ac11_the_docs_name_the_argument_the_methods_and_the_attribute(word):
    """AC-11 / FR-07: some .rst page under docs/source/ names use_cache, start_cache, stop_cache and cached_length (each as a whole word)."""
    assert any(whole_word(word).search(t) for t in docs().values()), word + ' is not named in docs/source/'


def test_ac11_the_docs_put_the_names_with_their_classes():
    """AC-11 / FR-07: some page names MultiHeadAttention together with start_cache and cached_length; some page names GPT together with
    use_cache and generate; some page mentions the cache of keys and values (the words key and value, and cache)."""
    pages = list(docs().values())
    assert any(whole_word('MultiHeadAttention').search(t) and whole_word('start_cache').search(t) and whole_word('cached_length').search(t) for t in pages)
    assert any(whole_word('GPT').search(t) and whole_word('use_cache').search(t) and whole_word('generate').search(t) for t in pages)
    assert any('cache' in t.lower() and 'key' in t.lower() and 'value' in t.lower() and whole_word('use_cache').search(t) for t in pages)


def test_ac11_the_docs_say_that_a_slide_of_the_window_ends_the_cache():
    """AC-11 / FR-07: the page that names use_cache also says what happens when the sequence is longer than max_length (the words window or
    slide, and max_length)."""
    pages = [t for t in docs().values() if whole_word('use_cache').search(t)]
    assert pages and any(('window' in t.lower() or 'slide' in t.lower()) and 'max_length' in t for t in pages)
