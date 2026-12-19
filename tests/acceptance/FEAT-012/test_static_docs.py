# -*- coding: utf-8 -*-
"""FEAT-012 AC-12 (static rules for functions.py, multihead.py, block.py and gpt.py; the existing functions of functions.py unchanged by stored
source digests; docs, docstrings; the backend __all__ lists and the names exported by the layer packages stored from ae180a0) and the static
rules of FEAT-008 AC-09 re-applied to the example (AC-11). There is NO test here that pins a file of the tree by digest (only the existing
functions of functions.py, by name), says that no other file changed (that is the verifier's reading, V-02), or fails because a later task adds
further arguments to GPT, MultiHeadAttention, TransformerBlock, options to the example or lines to shared files. The scanners are those of
FEAT-011 test_static_docs.py."""

import ast
import glob
import hashlib
import importlib
import inspect
import json
import os
import re
import sys

import pytest

import f12common as common

ROOT      = common.ROOT
LAYERS    = os.path.join(ROOT, 'ztlearn', 'dl', 'layers')
FUNCTIONS = os.path.join(LAYERS, 'attention', 'functions.py')
MULTIHEAD = os.path.join(LAYERS, 'attention', 'multihead.py')
BLOCK     = os.path.join(LAYERS, 'transformer', 'block.py')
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


def test_ac12_the_scanners_detect_what_they_look_for():
    """AC-12 (control of the scanners): the scanners flag non-ztlearn imports, relative imports, writing opens, plotting calls, numpy / torch
    imports in every form, augmented and subscript assignments, out= arguments, .T and array-method calls, and accept plain code."""
    bad = ast.parse('import numpy\nfrom . import x\nimport matplotlib.pyplot as plt\nopen("a", "w")\nopen("a", mode = "a")\nplt.savefig("x")\nplot_metric(1)\nplt.show()\nopen("b", "r+")\n')
    assert len(import_problems(bad)) == 3 and len(write_open_problems(bad)) == 6
    good = ast.parse('import argparse, math, sys\nfrom ztlearn import backend as B\nfrom ztlearn.utils import perplexity\nopen("a")\nopen("a", "r")\nopen("a", encoding = "utf-8")\n')
    assert import_problems(good) == [] and write_open_problems(good) == []
    bad = ast.parse('import numpy as np\nfrom torch import nn\nimportlib.import_module("numpy")\nx += 1\ny[0] = 2\nz[1] += 3\nf(a, out = b)\na.T\na.sum()\nself.w.value.copy()\n')
    assert len(rule_problems(bad)) == 10
    assert rule_problems(ast.parse('import math\nfrom ztlearn import backend as B\nx = B.exp(y) * 2\nself.a = 1\nB.sum(a)\n[1, 2].copy()\nmath.fsum(a)\n')) == []


# ------------------------------------------------------------------ the four library files

@pytest.mark.parametrize('path', [FUNCTIONS, MULTIHEAD, BLOCK, GPT_PY], ids = ['functions.py', 'multihead.py', 'block.py', 'gpt.py'])
def test_ac12_the_four_files_follow_the_rules_and_do_not_ask_about_the_backend_or_the_mode(path):
    """AC-12 / section 6: the file imports neither numpy nor torch, has no in-place write (no augmented assignment, no subscript assignment,
    no out=), no .T attribute, no array-method call outside B, a standard-library module or a literal, and contains none of get_backend,
    set_backend, get_differentiation, set_differentiation, get_auto_engine, autodiff, ZTLEARN_BACKEND, ZTLEARN_DIFF."""
    assert os.path.isfile(path)
    text = read(path)
    assert rule_problems(ast.parse(text)) == []
    for word in FORBIDDEN_WORDS:
        assert word not in text, word


def test_ac12_the_existing_functions_of_functions_py_are_unchanged():
    """AC-12 / FR-08 / section 6: every top-level function of ztlearn/dl/layers/attention/functions.py at ae180a0 (swap_last_axes, causal_mask,
    masked_softmax, attend, attend_backward, scale_of) is still there with the same source text (sha256 of its source segment equals the
    stored digest)."""
    want = stored('functions_ae180a0.json')
    text = read(FUNCTIONS)
    now  = {n.name: hashlib.sha256(ast.get_source_segment(text, n).encode('utf-8')).hexdigest() for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)}
    assert sorted(want) == ['attend', 'attend_backward', 'causal_mask', 'masked_softmax', 'scale_of', 'swap_last_axes']
    for name, digest in want.items():
        assert name in now, name + ' was removed'
        assert now[name] == digest, name + ' was changed'


def test_ac12_functions_py_gains_the_functions_of_the_rotation():
    """AC-12 / section 4: functions.py defines at least two new top-level functions (the tables and the rotation with its inverse; their
    names are the implementer's choice) and multihead.py imports from .functions more names than at ae180a0 (attend, attend_backward,
    causal_mask) and calls them."""
    old  = set(stored('functions_ae180a0.json'))
    text = read(FUNCTIONS)
    new  = [n.name for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name not in old]
    assert len(new) >= 2, new
    tree = ast.parse(read(MULTIHEAD))
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and (n.module or '').endswith('functions') for a in n.names}
    assert imported - {'attend', 'attend_backward', 'causal_mask'}, imported
    called = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert (imported - {'attend', 'attend_backward', 'causal_mask'}) & called


def test_ac12_the_rotation_is_written_against_the_backend_and_the_tables_are_kept_out_of_the_gradient():
    """AC-12 / section 4: the new functions of functions.py call B functions and mention detach (the cosine and sine tables are kept out of
    the gradient with B.detach) and the base 10000; no numpy or torch name appears in the file."""
    text = read(FUNCTIONS)
    assert 'B.detach' in text and '10000' in text and 'numpy' not in text and 'torch' not in text and not re.search(r'(?<![A-Za-z0-9_])np\.', text)


def test_ac12_multihead_py_and_block_py_name_the_argument():
    """AC-12 / FR-01 / FR-03: multihead.py and block.py name rotary in their source; block.py passes it to the attention sublayer, and
    gpt.py passes rotary = True to the blocks; MultiHeadAttention still defines its own forward and backward, and GPT is still the one
    class of gpt.py with no layer defined there."""
    assert 'rotary' in read(MULTIHEAD) and 'rotary' in read(BLOCK) and 'rotary' in read(GPT_PY)
    tree = ast.parse(read(MULTIHEAD))
    mha  = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MultiHeadAttention'][0]
    assert {'forward', 'backward'} <= {n.name for n in mha.body if isinstance(n, ast.FunctionDef)}
    gpt_tree = ast.parse(read(GPT_PY))
    assert [n.name for n in gpt_tree.body if isinstance(n, ast.ClassDef)] == ['GPT']
    called = {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, 'id', None) for n in ast.walk(gpt_tree) if isinstance(n, ast.Call)}
    assert not called & {'add_parameter', 'build_sublayer'}
    assert {'context_start', 'top_k_count', 'MixtureOfExperts', 'TiedDense', 'TransformerBlock'} <= called


def test_ac12_the_multi_head_attention_docstring_gives_the_rotation_and_cites_the_paper():
    """AC-12 / FR-07: the docstring of MultiHeadAttention names rotary (whole word), gives the rotation (the angle with the base 10000, the
    pairs of features, cos and sin, and says that the value is not rotated and that no parameter is added) and cites the RoPE paper
    (RoFormer, Su et al., with a URL)."""
    from ztlearn.dl.layers import MultiHeadAttention
    doc = inspect.getdoc(MultiHeadAttention)
    assert whole_word('rotary').search(doc) and '10000' in doc and 'cos' in doc and 'sin' in doc
    low = doc.lower()
    assert 'pair' in low and 'value' in low and ('no parameter' in low or 'without a parameter' in low or 'adds no' in low or 'not rotated' in low)
    assert 'not rotated' in low or 'value is not' in low or 'values are not' in low
    assert 'roformer' in low or 'rotary position' in low or 'rotary positional' in low
    assert 'Su' in doc and '2021' in doc and any(re.search(r'https?://\S+', l) and ('2104.09864' in l or 'arxiv' in l) for l in doc.splitlines())
    assert 'Vaswani' in doc and 'num_heads' in doc


def test_ac12_the_block_and_gpt_docstrings_describe_the_argument():
    """AC-12 / FR-07: the docstring of TransformerBlock names rotary and MultiHeadAttention; the docstring of GPT names positional,
    'rotary' and the missing positional layer, keeps tie_weights, num_experts, expert_top_k, MixtureOfExperts, its reference section with a
    URL and the table of layers (TransformerBlock)."""
    from ztlearn.dl.layers import TransformerBlock
    from ztlearn.dl.models import GPT
    block = inspect.getdoc(TransformerBlock)
    assert whole_word('rotary').search(block)
    doc = inspect.getdoc(GPT)
    for word in ('rotary', 'positional', 'tie_weights', 'num_experts', 'expert_top_k', 'MixtureOfExperts', 'TransformerBlock'):
        assert whole_word(word).search(doc), word + ' is not described in the docstring of GPT'
    assert "'rotary'" in doc and 'reference' in doc.lower() and any(re.search(r'https?://\S+', l) for l in doc.splitlines())


def test_ac12_importing_gpt_on_numpy_does_not_import_torch():
    """AC-12 / import rules: on the numpy backend `import ztlearn, ztlearn.dl.models` and the construction and a forward pass of a rotary GPT
    do not import torch (fresh interpreter)."""
    code = ('import sys, ztlearn, ztlearn.dl.models as m; g = m.GPT(5, 4, 4, 1, 2, positional = "rotary"); '
            'import numpy as np; out = g.forward(np.zeros((2, 4), dtype = np.int64)); assert out.shape == (2, 4, 5); assert "torch" not in sys.modules')
    proc = common.run([sys.executable, '-c', code], timeout = 300)
    assert proc.returncode == 0, proc.stderr[-2000:]


def test_ac12_the_version_is_unchanged():
    """AC-12 / section 3: the version is well formed (the string is the dotted VERSION, VERSION is three ints) and at least 2.0.0; the exact release is checked by REL-001."""
    from ztlearn.__version__ import VERSION, __version__ as version_string
    assert len(VERSION) == 3 and all(type(part) is int for part in VERSION)
    assert version_string == '.'.join(map(str, VERSION))
    assert tuple(VERSION) >= (2, 0, 0)


# ------------------------------------------------------------------ exports and backends

def test_ac12_the_layer_packages_export_the_names_of_ae180a0():
    """AC-12 / section 4 (not exported from ztlearn.dl.layers): every public name of ztlearn.dl.layers, ztlearn.dl.layers.attention and
    ztlearn.dl.layers.transformer stored from ae180a0 is still present: no name is removed. Names added by a later task are tolerated."""
    want = stored('exports_ae180a0.json')
    for module, names in want.items():
        now = {n for n in dir(importlib.import_module(module)) if not n.startswith('_')}
        missing = sorted(set(names) - now)
        assert not missing, (module, missing)


def test_ac12_the_stored_all_lists_are_the_same_set_for_both_backends():
    """AC-12 (data): the stored __all__ lists (taken at ae180a0) have 119 unique names for each backend, the same set."""
    lists = stored('backend_all_ae180a0.json')
    assert len(lists['numpy']) == len(lists['torch']) == len(set(lists['numpy'])) == 119
    assert sorted(lists['numpy']) == sorted(lists['torch'])


@pytest.mark.parametrize('name', ['numpy', 'torch'])
def test_ac12_backend_all_lists_equal_the_stored_lists(name):
    """AC-12 / FR-08: the __all__ list of each backend equals the list stored at ae180a0 exactly (same names, same order): no backend
    function is added."""
    common.need(name)
    module = importlib.import_module('ztlearn.backend.{}_backend'.format(name))
    assert list(module.__all__) == stored('backend_all_ae180a0.json')[name]


# ------------------------------------------------------------------ docs

def test_ac12_the_docs_name_the_argument_and_the_option():
    """AC-12 / FR-07: the .rst files under docs/source/ name rotary and --positional."""
    pages = docs().values()
    for word in ('rotary', '--positional'):
        assert any(word in t for t in pages), word + ' is not named in docs/source/'


def test_ac12_the_docs_describe_the_argument_with_the_layer_the_value_with_the_model_and_the_option_with_the_example():
    """AC-12 / FR-07: some .rst page names MultiHeadAttention together with rotary (as whole words), some page names GPT together with
    positional and 'rotary', and some page names shakespeare_gpt.py together with --positional and rotary."""
    pages = docs().values()
    assert any(whole_word('MultiHeadAttention').search(t) and whole_word('rotary').search(t) for t in pages)
    assert any(whole_word('GPT').search(t) and whole_word('positional').search(t) and 'rotary' in t for t in pages)
    assert any('shakespeare_gpt.py' in t and '--positional' in t and 'rotary' in t for t in pages)


def test_ac12_the_docs_mention_the_rope_paper_and_the_relative_position_property():
    """AC-12 / FR-07: some .rst page that names rotary also names the RoPE paper (RoFormer or Su et al.) and says that the score depends on
    the distance (the word relative or distance)."""
    pages = [t for t in docs().values() if 'rotary' in t]
    assert any(('RoFormer' in t or 'Su et al' in t or '2104.09864' in t) for t in pages)
    assert any(('relative' in t.lower() or 'distance' in t.lower()) for t in pages)


# ------------------------------------------------------------------ the example (the rules of FEAT-008 AC-09, re-applied)

def test_ac11_the_example_exists_parses_and_imports_only_ztlearn_and_the_standard_library():
    """AC-11 / FEAT-008 AC-09: the example exists, is valid Python, and every import (also __import__ / import_module with a constant) is
    ztlearn or a standard-library module: no numpy, torch, matplotlib or relative import."""
    assert os.path.isfile(EXAMPLE)
    tree = ast.parse(read(EXAMPLE))
    assert imported_modules(tree)
    assert import_problems(tree) == []


def test_ac11_the_example_opens_no_file_for_writing_and_calls_no_plotting_or_saving_function():
    """AC-11 / FEAT-008 AC-09: no open() with a mode containing w, a, x or +, no write_text / write_bytes, no savefig, plot_* or show()
    call, no save call."""
    assert os.path.isfile(EXAMPLE)
    assert write_open_problems(ast.parse(read(EXAMPLE))) == []


def test_ac11_the_example_does_not_choose_the_backend_or_the_mode():
    """AC-11 / FEAT-008 AC-09: the example contains neither set_backend, set_differentiation, ZTLEARN_BACKEND nor ZTLEARN_DIFF, and does
    not write os.environ."""
    text = read(EXAMPLE)
    for word in ('set_backend', 'set_differentiation', 'ZTLEARN_BACKEND', 'ZTLEARN_DIFF', 'environ', 'putenv'):
        assert word not in text, word


def test_ac11_the_only_directory_the_example_reads_is_ztlearn_datasets_text():
    """AC-11 / FEAT-008 AC-09: the path constants point to ztlearn/datasets/text/, no string constant names another folder of
    ztlearn/datasets/ or a http(s) address; no listdir / glob / urlopen / urlretrieve / maybe_download call."""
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


def test_ac11_the_example_declares_the_option_with_its_choices_and_passes_it_to_gpt_by_keyword():
    """AC-11 / FR-06: the example calls add_argument with '--positional' whose choices are exactly learned, sinusoidal and rotary (in this
    order), whose default is 'learned', and calls GPT with the keyword positional whose value is args.positional (the other arguments of
    that call are not looked at; options and arguments of later tasks are tolerated)."""
    tree = ast.parse(read(EXAMPLE))
    adds = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'add_argument'
            and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == '--positional']
    assert len(adds) == 1
    keywords = {k.arg: k.value for k in adds[0].keywords}
    assert ast.literal_eval(keywords['choices']) in (['learned', 'sinusoidal', 'rotary'], ('learned', 'sinusoidal', 'rotary'))
    assert ast.literal_eval(keywords['default']) == 'learned'
    gpt_calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, 'id', None) == 'GPT']
    assert len(gpt_calls) == 1
    given = {k.arg: ast.unparse(k.value) for k in gpt_calls[0].keywords}
    assert 'positional' in given and 'args.positional' in given['positional'], given


def test_ac11_the_example_keeps_the_order_of_steps_of_feat_008():
    """AC-11 / FEAT-008 section 4: in the source the seed is set before the model is built, the model is compiled before the run line is
    printed, the epochs are trained one at a time (fit with epochs = 1) after the run line, and the text is generated last: B.seed, GPT,
    compile, print of the run line, fit, generate occur in this order."""
    text = read(EXAMPLE)
    marks = ['B.seed(', 'GPT(', 'model.compile(', "print('shakespeare gpt:", 'model.fit(', 'model.generate(']
    positions = [text.find(m) for m in marks]
    assert all(p >= 0 for p in positions), positions
    assert positions == sorted(positions), positions
