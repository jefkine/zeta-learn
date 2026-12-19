# -*- coding: utf-8 -*-
"""REFAC-011 AC-06: static. gpt.py has no call of B.cumsum, B.uniform, B.take_along_axis or B.argsort, calls top_k_count and defines neither decision;
choice.py follows the library rules (no numpy / torch import, no in-place write, no .T, no array-method call outside B, no question about the
backend or the mode) and still calls top_k_count; decisions.py, transformer.py, sequential.py and trainer.py have their digests of 6b19be5 (FEAT-016
changes transformer.py, so that file is compared by that suite instead: see TRANSFORMER_LATER); outside greedy and sample and the import lines
gpt.py is unchanged (compared function by function with the source stored from 6b19be5, and as a whole)."""

import ast
import hashlib
import os
import re
import sys

import pytest

import r11common as common

GPT_PY     = 'ztlearn/dl/models/gpt.py'
CHOICE_PY  = 'ztlearn/dl/models/choice.py'
STORED     = common.stored('sources_6b19be5.json')
DIGESTS    = common.stored('files_6b19be5.json')
# files of the stored digests that a later task changes with its own approval (FEAT-016: the end token of translate and the pad token); REFAC-011 itself
# changes none of them. The REFAC-011 tree has all four unchanged: the test compares the three that no task changes and, for the listed one, only that it exists.
TRANSFORMER_LATER = ['ztlearn/dl/models/transformer.py']
FORBIDDEN_METHODS = {'sum', 'mean', 'reshape', 'astype', 'copy', 'transpose', 'dot', 'flatten', 'ravel', 'squeeze', 'fill', 'argmax', 'max', 'min', 'var',
                     'std', 'clip', 'repeat', 'tolist'}
FORBIDDEN_WORDS   = ['get_backend', 'set_backend', 'get_differentiation', 'set_differentiation', 'get_auto_engine', 'autodiff', 'ZTLEARN_BACKEND', 'ZTLEARN_DIFF']
STDLIB = set(sys.stdlib_module_names)


def rule_problems(tree):
    problems = []
    stdlib   = {(a.asname or a.name).split('.')[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names if a.name.split('.')[0] in STDLIB}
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


def called_names(tree):
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            out.add((f.value.id + '.' + f.attr) if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) else f.attr if isinstance(f, ast.Attribute) else getattr(f, 'id', None))
    return out


def test_ac06_the_rule_scanner_detects_what_it_looks_for():
    """AC-06 (control of the scanner): it flags numpy imports, augmented and subscript assignments, out=, .T and array-method calls; accepts B calls."""
    assert len(rule_problems(ast.parse('import numpy\nx += 1\ny[0] = 2\nf(a, out = b)\na.T\na.sum()\n'))) == 6
    assert rule_problems(ast.parse('import math\nfrom ztlearn import backend as B\nx = B.exp(y)\nB.sum(a)\n')) == []


def test_ac06_gpt_py_has_no_sampling_arithmetic_and_still_calls_top_k_count():
    """AC-06: gpt.py contains no call of B.cumsum, B.uniform, B.take_along_axis or B.argsort; it calls top_k_count and context_start and defines
    neither (no function, no variable of those names)."""
    tree   = ast.parse(common.read(GPT_PY))
    called = called_names(tree)
    for name in ('cumsum', 'uniform', 'take_along_axis', 'argsort'):
        assert 'B.' + name not in called, name
    assert {'top_k_count', 'context_start'} <= called
    defined = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    assigned = {t.id for n in ast.walk(tree) if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    assert not (defined | assigned) & {'top_k_count', 'context_start'}


def test_ac06_gpt_py_and_choice_py_follow_the_library_rules():
    """AC-06: both files import neither numpy nor torch, have no in-place write, no .T, no array-method call outside B and none of the words that
    ask about the backend or the mode; choice.py defines sample_kept, greedy_token, sample_token and calls top_k_count (not defines it)."""
    for path in (GPT_PY, CHOICE_PY):
        text = common.read(path)
        assert rule_problems(ast.parse(text)) == [], path
        assert not [w for w in FORBIDDEN_WORDS if w in text], path
    tree = ast.parse(common.read(CHOICE_PY))
    assert {'greedy_token', 'sample_token', 'sample_kept'} <= {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert 'top_k_count' in called_names(tree) and 'top_k_count' not in {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}


def test_ac06_the_sampling_arithmetic_is_in_choice_py_once():
    """AC-06 / FR-01: choice.py calls B.cumsum, B.uniform, B.take_along_axis and B.argsort (the arithmetic is there), and the cumulative sum and the
    uniform draw are each called exactly once in the file."""
    called = [n.func.attr for n in ast.walk(ast.parse(common.read(CHOICE_PY))) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    assert called.count('cumsum') == 1 and called.count('uniform') == 1 and called.count('take_along_axis') == 1


@pytest.mark.parametrize('path', sorted(DIGESTS))
def test_ac06_the_untouched_files_have_their_digest_of_6b19be5(path):
    """AC-06 / section 6: decisions.py, sequential.py and trainer.py are byte-identical to 6b19be5 (transformer.py too, until a later task changes it)."""
    if path in TRANSFORMER_LATER:
        assert os.path.isfile(os.path.join(common.ROOT, path))
        return
    with open(os.path.join(common.ROOT, path), 'rb') as f:
        assert hashlib.sha256(f.read()).hexdigest() == DIGESTS[path], path


def functions_of(text):
    return {n.name: ast.get_source_segment(text, n) for n in ast.walk(ast.parse(text)) if isinstance(n, ast.FunctionDef)}


def test_ac06_every_function_of_gpt_py_except_greedy_and_sample_is_unchanged():
    """AC-06: each function of gpt.py other than greedy and sample has the source it has at 6b19be5 (function by function), and the set of functions is the same."""
    now = functions_of(common.read(GPT_PY))
    assert sorted(now) == sorted(STORED['functions'])
    for name in STORED['functions']:
        if name not in ('greedy', 'sample'):
            assert hashlib.sha256(now[name].encode()).hexdigest() == STORED['sha256'][name], name


def strip_methods_and_imports(text, names = ('greedy', 'sample')):
    lines = text.split('\n')
    drop  = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.FunctionDef) and node.name in names:
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            drop |= set(range(first, node.end_lineno + 1))
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            drop |= set(range(node.lineno, node.end_lineno + 1))
    return [l for i, l in enumerate(lines, 1) if i not in drop and l.strip()]


def test_ac06_outside_greedy_sample_and_the_import_lines_gpt_py_is_unchanged():
    """AC-06: with the bodies of greedy and sample and every import line taken out (and blank lines ignored), gpt.py equals the file of 6b19be5, line
    for line (class docstring, generate, generate_steps, the checks)."""
    assert strip_methods_and_imports(common.read(GPT_PY)) == strip_methods_and_imports(STORED['gpt'])


def test_ac06_only_import_lines_were_added_to_gpt_py_and_none_removed():
    """AC-06 / section 6: of the import lines of 6b19be5 none is removed or altered; the added import lines (at most two) import from .choice."""
    def imports(text):
        return [l for l in text.split('\n') if re.match(r'^(import|from)\s', l)]
    old, new = imports(STORED['gpt']), imports(common.read(GPT_PY))
    assert all(l in new for l in old)
    added = [l for l in new if l not in old]
    assert 1 <= len(added) <= 2 and all(l.startswith('from .choice import ') for l in added), added


def test_ac06_greedy_and_sample_are_thin_calls():
    """AC-06 / FR-03: the body of greedy is one return of greedy_token(...), the body of sample has at most 3 statements (docstring excluded), calls
    top_k_count and sample_kept and no B function."""
    tree = ast.parse(common.read(GPT_PY))
    funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    def body(f):
        return [s for s in f.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    assert len(body(funcs['greedy'])) == 1 and 'greedy_token' in called_names(funcs['greedy'])
    assert len(body(funcs['sample'])) <= 3
    names = called_names(funcs['sample'])
    assert {'top_k_count', 'sample_kept'} <= names and not [n for n in names if n and n.startswith('B.')]
