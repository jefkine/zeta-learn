# -*- coding: utf-8 -*-
"""FEAT-011 AC-13 (static rules for embedding.py and gpt.py, the class TiedDense, docs, docstrings, the backend __all__ lists stored from c42e7ff)
and the static rules of FEAT-008 AC-09 re-applied to the example (AC-12). There is NO test here that pins embedding.py, gpt.py, the example or the
tree by digest, says that no other file changed (that is the verifier's reading, V-02), or fails because a later task adds further arguments to
GPT, options to the example or lines to shared files. The scanners are those of FEAT-010 test_static_docs.py."""

import ast
import glob
import importlib
import inspect
import json
import os
import re
import sys

import pytest

import f11common as common

ROOT      = common.ROOT
LAYERS    = os.path.join(ROOT, 'ztlearn', 'dl', 'layers')
EMBEDDING = os.path.join(LAYERS, 'embedding.py')
GPT_PY    = os.path.join(ROOT, 'ztlearn', 'dl', 'models', 'gpt.py')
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


# ------------------------------------------------------------------ the scanners (the rules of FEAT-007 AC-15 and FEAT-008 AC-09)

FORBIDDEN_METHODS = {'sum', 'mean', 'reshape', 'astype', 'copy', 'transpose', 'dot', 'flatten', 'ravel', 'squeeze', 'fill', 'argmax', 'max',
                     'min', 'var', 'std', 'clip', 'repeat', 'tolist'}
FORBIDDEN_WORDS   = ['get_backend', 'set_backend', 'get_differentiation', 'set_differentiation', 'get_auto_engine', 'autodiff',
                     'ZTLEARN_BACKEND', 'ZTLEARN_DIFF']
LITERALS          = (ast.List, ast.Dict, ast.Set, ast.Tuple)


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
    """ open() with a mode that writes, write_text / write_bytes, savefig, plot_*, show(), save-like calls """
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


def test_ac13_the_scanners_detect_what_they_look_for():
    """AC-13 (control of the scanners): the scanners flag non-ztlearn imports, relative imports, writing opens, plotting calls, numpy / torch imports in every form,
    augmented and subscript assignments, out= arguments, .T and array-method calls, and accept plain code."""
    bad = ast.parse('import numpy\nfrom . import x\nimport matplotlib.pyplot as plt\nopen("a", "w")\nopen("a", mode = "a")\nplt.savefig("x")\nplot_metric(1)\nplt.show()\nopen("b", "r+")\n')
    assert len(import_problems(bad)) == 3 and len(write_open_problems(bad)) == 6
    good = ast.parse('import argparse, math, sys\nfrom ztlearn import backend as B\nfrom ztlearn.utils import perplexity\nopen("a")\nopen("a", "r")\nopen("a", encoding = "utf-8")\n')
    assert import_problems(good) == [] and write_open_problems(good) == []
    bad = ast.parse('import numpy as np\nfrom torch import nn\nimportlib.import_module("numpy")\nx += 1\ny[0] = 2\nz[1] += 3\nf(a, out = b)\na.T\na.sum()\nself.w.value.copy()\n')
    assert len(rule_problems(bad)) == 10
    assert rule_problems(ast.parse('import math\nfrom ztlearn import backend as B\nx = B.exp(y) * 2\nself.a = 1\nB.sum(a)\n[1, 2].copy()\nmath.fsum(a)\n')) == []


# ------------------------------------------------------------------ embedding.py and TiedDense

def class_node(tree, name):
    found = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name]
    assert len(found) == 1, name
    return found[0]


def test_ac13_embedding_py_follows_the_rules_and_does_not_ask_about_the_backend_or_the_mode():
    """AC-13 / section 6: embedding.py imports neither numpy nor torch, has no in-place write (no augmented assignment, no subscript
    assignment, no out=), no .T attribute, no array-method call outside B, a standard-library module or a literal, and contains none of
    get_backend, set_backend, get_differentiation, set_differentiation, get_auto_engine, autodiff, ZTLEARN_BACKEND, ZTLEARN_DIFF."""
    assert os.path.isfile(EMBEDDING)
    text = read(EMBEDDING)
    assert rule_problems(ast.parse(text)) == []
    for word in FORBIDDEN_WORDS:
        assert word not in text, word


def test_ac13_embedding_py_defines_the_embedding_and_the_tied_dense_layers():
    """AC-13 / section 4: embedding.py defines the class Embedding and, next to it, the class TiedDense; TiedDense defines __init__, forward and
    backward itself (the layer has its own backward in manual mode) and never calls add_parameter or build_sublayer (it owns no parameter)."""
    tree = ast.parse(read(EMBEDDING))
    names = [n.name for n in tree.body if isinstance(n, ast.ClassDef)]
    assert 'Embedding' in names and 'TiedDense' in names, names
    tied = class_node(tree, 'TiedDense')
    methods = {n.name for n in tied.body if isinstance(n, ast.FunctionDef)}
    assert {'__init__', 'forward', 'backward'} <= methods, methods
    called = {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, 'id', None) for n in ast.walk(tied) if isinstance(n, ast.Call)}
    assert 'add_parameter' not in called and 'build_sublayer' not in called


def test_ac13_the_tied_dense_class_is_written_against_the_backend():
    """AC-13 / section 6: the TiedDense class calls B.matmul and no numpy or torch function by name: its source mentions B.matmul and does not
    mention numpy, np. or torch."""
    text = read(EMBEDDING)
    tied = ast.get_source_segment(text, class_node(ast.parse(text), 'TiedDense'))
    assert 'B.matmul' in tied and 'numpy' not in tied and 'torch' not in tied and 'np.' not in tied


def test_ac13_the_embedding_class_names_tied_gradient_in_forward_and_backward():
    """AC-13 / section 4 / section 6: the Embedding class has the attribute tied_gradient, and its forward and its backward both mention it
    (forward clears it, backward adds it and clears it)."""
    text = read(EMBEDDING)
    tree = ast.parse(text)
    emb  = class_node(tree, 'Embedding')
    assert 'tied_gradient' in ast.get_source_segment(text, emb)
    for method in ('forward', 'backward'):
        node = [n for n in emb.body if isinstance(n, ast.FunctionDef) and n.name == method][0]
        assert 'tied_gradient' in ast.get_source_segment(text, node), method


def test_ac13_the_tied_dense_docstring_gives_the_forward_formula_and_says_where_the_gradient_goes():
    """AC-13 / section 6: the docstring of TiedDense is not empty and (1) gives the forward formula: a matrix product with `@` or `matmul` of
    the input and the transposed embedding weights (the word transpose, or ^T, or .T), (2) says where the gradient goes: it names
    tied_gradient, the Embedding layer and the word backward, (3) says that it owns no parameter."""
    doc = inspect.getdoc(common.tied_class()) or ''
    assert len(doc) > 200, doc
    low = doc.lower()
    assert ('@' in doc or 'matmul' in low) and ('transpose' in low or '^T' in doc or '.T' in doc), 'no forward formula'
    assert 'weights' in low and 'tied_gradient' in doc and 'Embedding' in doc and 'backward' in low
    assert 'no parameter' in low or 'without a parameter' in low or 'owns no' in low or 'does not own' in low


def test_ac13_the_layers_package_exports_the_class_and_keeps_the_embedding():
    """AC-13 / FR-07: a line of ztlearn/dl/layers/__init__.py names TiedDense and Embedding (whole words)."""
    text = read(os.path.join(LAYERS, '__init__.py'))
    assert whole_word('TiedDense').search(text) and whole_word('Embedding').search(text)


# ------------------------------------------------------------------ gpt.py

def test_ac13_gpt_py_follows_the_rules_and_does_not_ask_about_the_backend_or_the_mode():
    """AC-13 / section 6: gpt.py imports neither numpy nor torch, has no in-place write (no augmented assignment, no subscript assignment, no
    out=), no .T attribute, no array-method call outside B, a standard-library module or a literal, and contains none of get_backend,
    set_backend, get_differentiation, set_differentiation, get_auto_engine, autodiff, ZTLEARN_BACKEND, ZTLEARN_DIFF."""
    assert os.path.isfile(GPT_PY)
    text = read(GPT_PY)
    assert rule_problems(ast.parse(text)) == []
    for word in FORBIDDEN_WORDS:
        assert word not in text, word


def test_ac13_gpt_py_defines_exactly_one_class_and_no_layer_and_uses_the_tied_dense():
    """AC-13 / section 6: gpt.py defines exactly one class (GPT), never calls add_parameter or build_sublayer, defines no Layer subclass, still
    calls context_start, top_k_count and MixtureOfExperts and defines no function of those names, and now imports TiedDense and calls it."""
    tree    = ast.parse(read(GPT_PY))
    classes = [n.name for n in tree.body if isinstance(n, ast.ClassDef)]
    assert classes == ['GPT'], classes
    called = {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, 'id', None) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    assert not called & {'add_parameter', 'build_sublayer'}
    assert {'context_start', 'top_k_count', 'MixtureOfExperts', 'TiedDense'} <= called, called
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in ('context_start', 'top_k_count', 'TiedDense')]
    imported = [a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names]
    assert 'TiedDense' in imported and 'MixtureOfExperts' in imported


def test_ac13_the_gpt_docstring_describes_the_argument_and_the_layer():
    """AC-13 / FR-07: the docstring of GPT names tie_weights and TiedDense (whole words), keeps num_experts, expert_top_k and
    MixtureOfExperts, its reference section with a URL, and the table of layers still names TransformerBlock."""
    from ztlearn.dl.models import GPT
    doc = inspect.getdoc(GPT)
    for word in ('tie_weights', 'TiedDense', 'num_experts', 'expert_top_k', 'MixtureOfExperts'):
        assert whole_word(word).search(doc), word + ' is not described in the docstring of GPT'
    assert 'TransformerBlock' in doc and 'reference' in doc.lower() and any(re.search(r'https?://\S+', l) for l in doc.splitlines())


def test_ac13_importing_gpt_on_numpy_does_not_import_torch():
    """AC-13 / import rules: on the numpy backend `import ztlearn, ztlearn.dl.models` and the construction of a tied GPT do not import torch
    (fresh interpreter)."""
    code = ('import sys, ztlearn, ztlearn.dl.models as m; g = m.GPT(5, 4, 4, 1, 2, tie_weights = True); '
            'assert g.tie_weights is True; assert "torch" not in sys.modules')
    proc = common.run([sys.executable, '-c', code], timeout = 300)
    assert proc.returncode == 0, proc.stderr[-2000:]


def test_ac13_the_version_is_unchanged():
    """AC-13 / section 3: the version is well formed (the string is the dotted VERSION, VERSION is three ints) and at least 2.0.0; the exact release is checked by REL-001."""
    from ztlearn.__version__ import VERSION, __version__ as version_string
    assert len(VERSION) == 3 and all(type(part) is int for part in VERSION)
    assert version_string == '.'.join(map(str, VERSION))
    assert tuple(VERSION) >= (2, 0, 0)


# ------------------------------------------------------------------ docs

def test_ac13_the_docs_name_the_layer_the_argument_and_the_option():
    """AC-13 / FR-07: the .rst files under docs/source/ name TiedDense, tie_weights and --tie-weights."""
    pages = docs().values()
    for word in ('TiedDense', 'tie_weights', '--tie-weights'):
        assert any(word in t for t in pages), word + ' is not named in docs/source/'


def test_ac13_the_docs_describe_the_layer_with_the_embedding_the_argument_with_the_model_and_the_option_with_the_example():
    """AC-13 / FR-07: some .rst page names TiedDense together with Embedding (as whole words), some page names GPT together with tie_weights
    (as whole words), and some page names shakespeare_gpt.py together with --tie-weights."""
    pages = docs().values()
    assert any(whole_word('TiedDense').search(t) and whole_word('Embedding').search(t) for t in pages)
    assert any(whole_word('GPT').search(t) and whole_word('tie_weights').search(t) for t in pages)
    assert any('shakespeare_gpt.py' in t and '--tie-weights' in t for t in pages)


# ------------------------------------------------------------------ backends

def test_ac13_the_stored_all_lists_are_the_same_set_for_both_backends():
    """AC-13 (data): the stored __all__ lists (taken at c42e7ff) have 119 unique names for each backend, the same set."""
    lists = stored('backend_all_c42e7ff.json')
    assert len(lists['numpy']) == len(lists['torch']) == len(set(lists['numpy'])) == 119
    assert sorted(lists['numpy']) == sorted(lists['torch'])


@pytest.mark.parametrize('name', ['numpy', 'torch'])
def test_ac13_backend_all_lists_equal_the_stored_lists(name):
    """AC-13 / FR-08: the __all__ list of each backend equals the list stored at c42e7ff exactly (same names, same order): no backend function
    is added."""
    common.need(name)
    module = importlib.import_module('ztlearn.backend.{}_backend'.format(name))
    assert list(module.__all__) == stored('backend_all_c42e7ff.json')[name]


# ------------------------------------------------------------------ the example (the rules of FEAT-008 AC-09, re-applied)

def test_ac12_the_example_exists_parses_and_imports_only_ztlearn_and_the_standard_library():
    """AC-12 / FEAT-008 AC-09: the example exists, is valid Python, and every import (also __import__ / import_module with a constant) is
    ztlearn or a standard-library module: no numpy, torch, matplotlib or relative import."""
    assert os.path.isfile(EXAMPLE)
    tree = ast.parse(read(EXAMPLE))
    assert imported_modules(tree)
    assert import_problems(tree) == []


def test_ac12_the_example_opens_no_file_for_writing_and_calls_no_plotting_or_saving_function():
    """AC-12 / FEAT-008 AC-09: no open() with a mode containing w, a, x or +, no write_text / write_bytes, no savefig, plot_* or show() call,
    no save call."""
    assert os.path.isfile(EXAMPLE)
    assert write_open_problems(ast.parse(read(EXAMPLE))) == []


def test_ac12_the_example_does_not_choose_the_backend_or_the_mode():
    """AC-12 / FEAT-008 AC-09: the example contains neither set_backend, set_differentiation, ZTLEARN_BACKEND nor ZTLEARN_DIFF, and does not
    write os.environ."""
    assert os.path.isfile(EXAMPLE)
    text = read(EXAMPLE)
    for word in ('set_backend', 'set_differentiation', 'ZTLEARN_BACKEND', 'ZTLEARN_DIFF', 'environ', 'putenv'):
        assert word not in text, word


def test_ac12_the_only_directory_the_example_reads_is_ztlearn_datasets_text():
    """AC-12 / FEAT-008 AC-09: the path constants point to ztlearn/datasets/text/, no string constant names another folder of
    ztlearn/datasets/ or a http(s) address; no listdir / glob / urlopen / urlretrieve / maybe_download call."""
    assert os.path.isfile(EXAMPLE)
    tree   = ast.parse(read(EXAMPLE))
    consts = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    assert [c for c in consts if 'ztlearn/datasets/text' in c.replace('\\', '/')] or {'ztlearn', 'datasets', 'text'} <= set(consts)
    for c in consts:
        norm = c.replace('\\', '/')
        if 'datasets/' in norm:
            assert 'datasets/text' in norm, c
        assert not re.search(r'https?://', c), c
    called = {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, 'id', None) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    assert not called & {'listdir', 'scandir', 'glob', 'iglob', 'walk', 'urlopen', 'urlretrieve', 'maybe_download', 'fetch_tinyshakespeare', 'system', 'Popen', 'run'}, called


def test_ac12_the_example_declares_the_flag_as_a_switch_and_passes_it_to_gpt_by_keyword():
    """AC-12 / FR-06: the example calls add_argument with '--tie-weights' (a switch: action 'store_true', so it takes no value) and calls GPT
    with the keyword tie_weights whose value is args.tie_weights (the other arguments of that call are not looked at, and added options or
    arguments of later tasks are tolerated)."""
    tree = ast.parse(read(EXAMPLE))
    adds = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'add_argument'
            and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == '--tie-weights']
    assert len(adds) == 1
    keywords = {k.arg: k.value for k in adds[0].keywords}
    assert isinstance(keywords.get('action'), ast.Constant) and keywords['action'].value == 'store_true', keywords
    assert 'type' not in keywords
    gpt_calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, 'id', None) == 'GPT']
    assert len(gpt_calls) == 1
    given = {k.arg: ast.unparse(k.value) for k in gpt_calls[0].keywords}
    assert 'tie_weights' in given and 'args.tie_weights' in given['tie_weights'], given


def test_ac12_the_example_keeps_the_order_of_steps_of_feat_008():
    """AC-12 / FEAT-008 section 4: in the source the seed is set before the model is built, the model is compiled before the run line is
    printed, the epochs are trained one at a time (fit with epochs = 1) after the run line, and the text is generated last: B.seed, GPT,
    compile, print of the run line, fit, generate occur in this order."""
    text = read(EXAMPLE)
    marks = ['B.seed(', 'GPT(', 'model.compile(', "print('shakespeare gpt:", 'model.fit(', 'model.generate(']
    positions = [text.find(m) for m in marks]
    assert all(p >= 0 for p in positions), positions
    assert positions == sorted(positions), positions
