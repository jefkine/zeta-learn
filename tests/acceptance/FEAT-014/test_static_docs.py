# -*- coding: utf-8 -*-
"""FEAT-014 AC-10: static rules for the two new files (attention/cross.py, transformer/decoder.py), the class docstrings (formulas and the
citation of Vaswani et al., 2017), the three __init__.py files, the docs, the import rules (no torch on the numpy backend) and the version.
There is NO test here that pins a file of the tree by digest (AC-09 does that for the five files the spec names), says that no other file
changed (that is the verifier's reading, V-01), or looks at the names of private attributes. The scanner is that of FEAT-013 test_static_docs.py."""

import ast
import glob
import inspect
import os
import re
import sys

import pytest

import f14common as common

ROOT        = common.ROOT
LAYERS      = os.path.join(ROOT, 'ztlearn', 'dl', 'layers')
CROSS       = os.path.join(LAYERS, 'attention', 'cross.py')
DECODER     = os.path.join(LAYERS, 'transformer', 'decoder.py')
STDLIB      = common.STDLIB
read        = common.read
whole_word  = common.whole_word


def docs():
    return {os.path.relpath(p, ROOT): read(p) for p in sorted(glob.glob(os.path.join(ROOT, 'docs', 'source', '**', '*.rst'), recursive = True))}


# ------------------------------------------------------------------ the scanner (the rules of FEAT-007 AC-15, as in FEAT-012 / FEAT-013)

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


def test_ac10_the_scanner_detects_what_it_looks_for():
    """AC-10 (control of the scanner): it flags numpy / torch imports in every form, augmented and subscript assignments, out= arguments, .T
    and array-method calls, and accepts plain code (the assignment of a new value to an attribute, B calls)."""
    bad = ast.parse('import numpy as np\nfrom torch import nn\nimportlib.import_module("numpy")\nx += 1\ny[0] = 2\nz[1] += 3\nf(a, out = b)\na.T\na.sum()\nself.w.value.copy()\n')
    assert len(rule_problems(bad)) == 10
    assert rule_problems(ast.parse('import math\nfrom ztlearn import backend as B\nx = B.exp(y) * 2\nself.a = self.a + 1\nB.sum(a)\n[1, 2].copy()\nmath.fsum(a)\n')) == []


@pytest.mark.parametrize('path', [CROSS, DECODER], ids = ['cross.py', 'decoder.py'])
def test_ac10_the_new_files_follow_the_rules_and_do_not_ask_about_the_backend_or_the_mode(path):
    """AC-10 / sections 3 and 6: the file exists, imports neither numpy nor torch, has no in-place write (no augmented assignment of any kind,
    no subscript assignment, no out=), no .T attribute, no array-method call outside B, a standard-library module or a literal, and contains
    none of get_backend, set_backend, get_differentiation, set_differentiation, get_auto_engine, autodiff, ZTLEARN_BACKEND, ZTLEARN_DIFF
    (nothing under ztlearn/dl/ imports the tape or asks for the mode)."""
    assert os.path.isfile(path), path + ' does not exist'
    text = read(path)
    assert rule_problems(ast.parse(text)) == []
    for word in FORBIDDEN_WORDS:
        assert word not in text, word


@pytest.mark.parametrize('path, name', [(CROSS, 'CrossAttention'), (DECODER, 'DecoderBlock')], ids = ['cross.py', 'decoder.py'])
def test_ac10_each_file_defines_its_class_at_the_top_level_and_the_package_exports_it(path, name):
    """AC-10 / section 6: the file defines the class at module level, and the __init__.py of its package and ztlearn/dl/layers/__init__.py
    each re-export it explicitly (an import statement naming the class)."""
    assert os.path.isfile(path), path + ' does not exist'
    assert name in [n.name for n in ast.parse(read(path)).body if isinstance(n, ast.ClassDef)]
    for init in (os.path.join(os.path.dirname(path), '__init__.py'), os.path.join(LAYERS, '__init__.py')):
        imported = [a.name for n in ast.walk(ast.parse(read(init))) if isinstance(n, ast.ImportFrom) for a in n.names]
        assert name in imported, '{} does not import {}'.format(init, name)


def test_ac10_the_layers_do_not_import_the_optimizers_or_the_models():
    """AC-10: the two new files import neither ztlearn.optimizers nor ztlearn.dl.models (layers do not hold optimizers, REFAC-004) and do not
    mention OptimizationFunction."""
    for path in (CROSS, DECODER):
        text = read(path)
        assert 'OptimizationFunction' not in text and not re.search(r'(from|import)\s+[\w\.]*(optimizers|models)\b', text), path


# ------------------------------------------------------------------ docstrings

def test_ac10_the_cross_attention_docstring_gives_its_formulas_and_cites_vaswani():
    """AC-10 / section 4: the docstring of CrossAttention states that the queries come from x and the keys and values from the context, gives
    the formulas (the sublayer names query, key, value, output, the split into heads, softmax, sqrt(d), the shapes), says that attention_weights is
    (N, h, T, S) and that backward returns [grad_x, grad_context], and cites Vaswani et al., 2017 with a link."""
    from ztlearn.dl.layers import CrossAttention
    doc = inspect.getdoc(CrossAttention) or ''
    assert len(doc) >= 400, len(doc)
    for word in ('query', 'key', 'value', 'output', 'context', 'softmax', 'attention_weights', 'grad_context'):
        assert whole_word(word).search(doc), word
    assert 'sqrt(d)' in doc and '[x, context]' in doc and 'Vaswani' in doc and '2017' in doc
    assert re.search(r'https?://(www\.)?arxiv\.org/(abs|pdf)/1706\.03762', doc), 'no link to the paper'
    assert re.search(r'K\^T|K\.T|key\^T|transpose', doc), 'the score formula Q K^T is not written'


def test_ac10_the_decoder_block_docstring_gives_its_formulas_and_cites_vaswani():
    """AC-10 / section 4: the docstring of DecoderBlock names the six sublayers (norm_1, attention, norm_2, cross_attention, norm_3,
    feed_forward) and dropout_1 to dropout_3, gives the three lines (a, b, y with drop_1, drop_2, drop_3), says that the context is not
    normalised, that causal applies to the self-attention, names attention_weights and cross_attention_weights and cites Vaswani et al.,
    2017 with a link."""
    from ztlearn.dl.layers import DecoderBlock
    doc = inspect.getdoc(DecoderBlock) or ''
    assert len(doc) >= 400, len(doc)
    for word in ('norm_1', 'attention', 'norm_2', 'cross_attention', 'norm_3', 'feed_forward', 'dropout_1', 'dropout_3', 'drop_1', 'drop_2', 'drop_3',
                 'attention_weights', 'cross_attention_weights', 'causal', 'normalization', 'context'):
        assert whole_word(word).search(doc), word
    assert re.search(r'\ba\s*=\s*x\s*\+', doc) and re.search(r'\bb\s*=\s*a\s*\+', doc) and re.search(r'\by\s*=\s*b\s*\+', doc), 'the three lines are not written'
    assert 'Vaswani' in doc and '2017' in doc and re.search(r'https?://(www\.)?arxiv\.org/(abs|pdf)/1706\.03762', doc)
    assert 'not normalis' in doc.lower() or 'does not normalise' in doc.lower() or 'no normalis' in doc.lower() or 'not normaliz' in doc.lower(), \
        'the docstring does not say that the context is not normalised'


# ------------------------------------------------------------------ import rules and version

def test_ac10_importing_and_running_the_new_layers_on_numpy_does_not_import_torch():
    """AC-10 / import rules: on the numpy backend `import ztlearn`, the construction, build and forward and backward of both new layers do not
    import torch (fresh interpreter)."""
    code = ('import sys, numpy as np, ztlearn\n'
            'from ztlearn.dl.layers import CrossAttention, DecoderBlock\n'
            'for cls in (CrossAttention, DecoderBlock):\n'
            '    l = cls(2); l.build([(3, 4), (5, 6)])\n'
            '    out = l.forward([np.ones((2, 3, 4), dtype = "float32"), np.ones((2, 5, 6), dtype = "float32")], True)\n'
            '    assert out.shape == (2, 3, 4)\n'
            '    gx, gc = l.backward(np.ones_like(out)); assert gx.shape == (2, 3, 4) and gc.shape == (2, 5, 6)\n'
            'assert "torch" not in sys.modules\n')
    proc = common.run([sys.executable, '-c', code], timeout = 300)
    assert proc.returncode == 0, proc.stderr[-2000:]


def test_ac10_the_version_is_unchanged():
    """AC-10 / section 3: the version is well formed (the string is the dotted VERSION, VERSION is three ints) and at least 2.0.0; the exact release is checked by REL-001."""
    from ztlearn.__version__ import VERSION, __version__ as version_string
    assert len(VERSION) == 3 and all(type(part) is int for part in VERSION)
    assert version_string == '.'.join(map(str, VERSION))
    assert tuple(VERSION) >= (2, 0, 0)


# ------------------------------------------------------------------ docs

def test_ac10_the_docs_name_the_two_layers_the_pair_and_the_cross_attention_weights():
    """AC-10 / FR-06: .rst pages under docs/source/ name CrossAttention and DecoderBlock (whole words), the pair [x, context], and
    cross_attention_weights."""
    pages = docs().values()
    assert pages
    for pattern, label in ((whole_word('CrossAttention'), 'CrossAttention'), (whole_word('DecoderBlock'), 'DecoderBlock'),
                           (re.compile(re.escape('[x, context]')), '[x, context]'), (whole_word('cross_attention_weights'), 'cross_attention_weights')):
        assert any(pattern.search(t) for t in pages), label + ' is not named in docs/source/'


def test_ac10_the_docs_describe_the_two_input_convention_with_the_layers():
    """AC-10 / FR-06: some page names CrossAttention together with the pair [x, context] and the returned gradients (grad_context, or 'two
    gradients' / 'pair of gradients'); some page names DecoderBlock together with cross_attention_weights and the words 'two-input' (or
    'two input'), and some page says that Sequential, Stack and Residual do not take such a layer."""
    pages = list(docs().values())
    assert any(whole_word('CrossAttention').search(t) and '[x, context]' in t and ('grad_context' in t or 'gradients' in t) for t in pages)
    assert any(whole_word('DecoderBlock').search(t) and whole_word('cross_attention_weights').search(t) and re.search(r'two[- ]input', t, re.I) for t in pages)
    assert any(re.search(r'two[- ]input', t, re.I) and whole_word('Sequential').search(t) and whole_word('Stack').search(t) and whole_word('Residual').search(t)
               for t in pages), 'no page says which containers do not take a two-input layer'


def test_ac10_the_docs_pages_that_exist_still_name_the_earlier_layers():
    """AC-10 (control): the docs still name MultiHeadAttention and TransformerBlock (the new text was added, nothing was removed)."""
    pages = docs().values()
    for name in ('MultiHeadAttention', 'TransformerBlock'):
        assert any(whole_word(name).search(t) for t in pages), name
