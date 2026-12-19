# -*- coding: utf-8 -*-
"""FEAT-016 AC-13: static and docs. Library rules in every file this task changes (no numpy / torch import, no in-place write, no .T, no array-method call outside
B, no question about the backend or the mode); attention/functions.py keeps its six functions by source digest (ae180a0) and nine results (60c0b41: checked by the
suites of FEAT-012 and FEAT-013, which stay in the quick run), and no new backend function is added (both __all__ lists have 119 names); Trainer, Sequential,
decisions.py and the backend have their digests of 6b19be5 (gpt.py and choice.py are changed by REFAC-011 and are compared by that suite, so here they are only
required to exist and to keep calling top_k_count); the docstrings name mask, context_mask, pad_token, end_token, the right-padding rule and the -1 label; the
.rst pages name them; the example imports no torch and does not ask which backend is active."""

import ast
import hashlib
import importlib
import inspect
import json
import os
import re
import sys

import pytest

import f16common as common

ROOT = common.ROOT
CHANGED = ['ztlearn/dl/layers/attention/multihead.py', 'ztlearn/dl/layers/attention/cross.py', 'ztlearn/dl/layers/transformer/block.py',
           'ztlearn/dl/layers/transformer/decoder.py', 'ztlearn/dl/layers/transformer/encoder_decoder.py', 'ztlearn/dl/models/transformer.py', 'ztlearn/objectives.py',
           'ztlearn/utils/tokenizer.py']
FORBIDDEN_METHODS = {'sum', 'mean', 'reshape', 'astype', 'copy', 'transpose', 'dot', 'flatten', 'ravel', 'squeeze', 'fill', 'argmax', 'max', 'min', 'var', 'std', 'clip',
                     'repeat', 'tolist'}
FORBIDDEN_WORDS = ['get_backend', 'set_backend', 'get_differentiation', 'set_differentiation', 'get_auto_engine', 'autodiff', 'ZTLEARN_BACKEND', 'ZTLEARN_DIFF']
STDLIB = set(sys.stdlib_module_names)
UNCHANGED = {'ztlearn/dl/models/trainer.py': None, 'ztlearn/dl/models/sequential.py': None, 'ztlearn/dl/models/decisions.py': None}


def rule_problems(tree):
    problems = []
    stdlib = {(a.asname or a.name).split('.')[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names if a.name.split('.')[0] in STDLIB}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name.split('.')[0] in ('numpy', 'torch') for a in node.names):
            problems.append(('import', node.lineno))
        if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or '').split('.')[0] in ('numpy', 'torch'):
            problems.append(('import', node.lineno))
        if isinstance(node, ast.AugAssign):
            problems.append(('augmented assignment', node.lineno))
        if isinstance(node, ast.Attribute) and node.attr == 'T':
            problems.append(('.T', node.lineno))
        if isinstance(node, ast.Call):
            problems += [('out=', node.lineno) for k in node.keywords if k.arg == 'out']
            f = node.func
            if isinstance(f, ast.Attribute) and f.attr in FORBIDDEN_METHODS:
                owner = f.value
                if not ((isinstance(owner, ast.Name) and (owner.id == 'B' or owner.id in stdlib)) or isinstance(owner, (ast.List, ast.Dict, ast.Set, ast.Tuple))):
                    problems.append(('method .{}()'.format(f.attr), node.lineno))
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        for t in targets:
            problems += [('subscript assignment', node.lineno) for s in ast.walk(t) if isinstance(s, ast.Subscript)]
    return problems


def test_ac13_the_scanner_detects_what_it_looks_for():
    """AC-13 (control of the scanner)."""
    assert len(rule_problems(ast.parse('import numpy\nx += 1\ny[0] = 2\nf(a, out = b)\na.T\na.sum()\n'))) == 6
    assert rule_problems(ast.parse('import math\nfrom ztlearn import backend as B\nx = B.exp(y)\nB.sum(a)\n')) == []


@pytest.mark.parametrize('path', CHANGED)
def test_ac13_the_changed_files_follow_the_library_rules(path):
    """AC-13: no numpy / torch import, no in-place write (no augmented assignment, no subscript assignment, no out=), no .T, no array-method call outside B, and none
    of the words that ask about the backend or the mode; the mask is not kept in a list or tuple attribute (no `self.<name> = [` / `(` holding a mask)."""
    text = common.read(path)
    assert rule_problems(ast.parse(text)) == [], path
    assert not [w for w in FORBIDDEN_WORDS if w in text], path
    assert not re.search(r'self\.\w*mask\w*\s*=\s*[\[\(]', text), path


def test_ac13_the_attention_functions_are_unchanged_and_no_backend_function_is_added():
    """AC-13 / section 6: the six functions of attention/functions.py that FEAT-012 pins have the source digests stored by FEAT-012; both backend __all__ lists
    have 119 names and are the same set."""
    with open(os.path.join(ROOT, 'tests', 'acceptance', 'FEAT-012', 'functions_ae180a0.json')) as f:
        want = json.load(f)
    text = common.read('ztlearn/dl/layers/attention/functions.py')
    now  = {n.name: hashlib.sha256(ast.get_source_segment(text, n).encode()).hexdigest() for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)}
    assert all(now.get(k) == v for k, v in want.items())
    names = {}
    for backend in ('numpy', 'torch'):
        common.need(backend)
        names[backend] = list(importlib.import_module('ztlearn.backend.{}_backend'.format(backend)).__all__)
    assert len(names['numpy']) == 119 and sorted(names['numpy']) == sorted(names['torch'])


@pytest.mark.parametrize('path', sorted(UNCHANGED))
def test_ac13_trainer_sequential_and_decisions_are_byte_identical_to_6b19be5(path):
    """AC-13 / section 6: trainer.py, sequential.py and decisions.py have the sha256 they have at 6b19be5 (stored by REFAC-011 gen_stored.py); the backend, autodiff
    and differentiation packages are covered by FEAT-003 to FEAT-005 digests, which stay in the quick run."""
    with open(os.path.join(ROOT, 'tests', 'acceptance', 'REFAC-011', 'files_6b19be5.json')) as f:
        want = json.load(f)
    with open(os.path.join(ROOT, path), 'rb') as f:
        assert hashlib.sha256(f.read()).hexdigest() == want[path]


def test_ac13_gpt_and_choice_still_call_top_k_count():
    """AC-13: gpt.py and choice.py exist and call top_k_count (REFAC-011 compares their content; FEAT-016 does not change them)."""
    for path in ('ztlearn/dl/models/gpt.py', 'ztlearn/dl/models/choice.py'):
        assert any(isinstance(n, ast.Call) and getattr(n.func, 'id', None) == 'top_k_count' for n in ast.walk(ast.parse(common.read(path)))), path


def doc(obj):
    return inspect.getdoc(obj) or ''


def test_ac13_the_docstrings_name_the_arguments_and_the_rules():
    """AC-13: the docstrings of MultiHeadAttention and TransformerBlock name mask (whole word), those of CrossAttention and DecoderBlock context_mask, EncoderDecoder
    and Transformer pad_token, translate end_token and pad_token, seq2seq_pairs pad_token and the right-padding rule ('right'), the objective class the label
    -1 and ignored positions."""
    from ztlearn.dl import layers
    from ztlearn.dl.models import Transformer
    from ztlearn.objectives import MaskedSparseCategoricalCrossEntropy
    from ztlearn.utils import seq2seq_pairs
    for cls in (layers.MultiHeadAttention, layers.TransformerBlock):
        assert common.whole_word('mask').search(doc(cls)), cls
        assert common.whole_word('mask').search(doc(cls.forward)) or common.whole_word('mask').search(doc(cls)), cls
    for cls in (layers.CrossAttention, layers.DecoderBlock):
        assert common.whole_word('context_mask').search(doc(cls)), cls
    for cls in (layers.EncoderDecoder, Transformer):
        assert common.whole_word('pad_token').search(doc(cls)), cls
    assert common.whole_word('end_token').search(doc(Transformer.translate)) and common.whole_word('pad_token').search(doc(Transformer.translate))
    assert common.whole_word('pad_token').search(doc(seq2seq_pairs)) and 'right' in doc(seq2seq_pairs).lower()
    text = doc(MaskedSparseCategoricalCrossEntropy)
    assert '-1' in text and 'ignor' in text.lower() and 'ignore_label' in text


def test_ac13_the_rst_pages_name_the_new_names():
    """AC-13: .rst pages under docs/source/ name masked_sparse_categorical_crossentropy (or masked_scce), pad_token, end_token, context_mask and MultiHeadAttention
    together with mask, and seq2seq_pairs together with pad_token."""
    pages = []
    for base, _, names in os.walk(os.path.join(ROOT, 'docs', 'source')):
        pages += [common.read(os.path.join(base, n)) for n in names if n.endswith('.rst')]
    joined = '\n'.join(pages)
    for word in ('masked_scce', 'pad_token', 'end_token', 'context_mask'):
        assert common.whole_word(word).search(joined), word
    assert any(common.whole_word('seq2seq_pairs').search(p) and common.whole_word('pad_token').search(p) for p in pages)
    assert any(common.whole_word('MultiHeadAttention').search(p) and common.whole_word('mask').search(p) for p in pages)


def test_ac13_the_example_imports_no_torch_and_does_not_ask_about_the_backend():
    """AC-13: the example has no torch import and none of the words that ask about the backend or the mode, and defines --min-digits."""
    text = common.read('examples/text/seq2seq/seq2seq_transformer.py')
    assert not re.search(r'^\s*(import|from)\s+torch', text, re.M) and not [w for w in FORBIDDEN_WORDS if w in text]
    assert "'--min-digits'" in text
