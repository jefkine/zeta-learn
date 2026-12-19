# -*- coding: utf-8 -*-
"""FEAT-015 AC-11: static rules for the new library files (transformer/encoder_decoder.py, models/transformer.py, any other new module in
models/, and the whole of utils/tokenizer.py, which gained one function), the call of top_k_count by the model (and no definition of it), the class
docstrings (structure, citation of Vaswani et al., 2017), the three __init__.py exports, the docs, the import rules (no torch on the numpy backend)
and the version. There is NO test here that pins a file of the tree by digest (AC-10 does that for the files the spec names), says that no other
file changed (that is the verifier's reading, V-02), or looks at the names of private attributes. The scanner is that of FEAT-014 test_static_docs.py."""

import ast
import glob
import inspect
import os
import re
import sys

import pytest

import f15common as common

ROOT        = common.ROOT
LAYERS      = os.path.join(ROOT, 'ztlearn', 'dl', 'layers')
MODELS      = os.path.join(ROOT, 'ztlearn', 'dl', 'models')
ENC_DEC     = os.path.join(LAYERS, 'transformer', 'encoder_decoder.py')
TRANSFORMER = os.path.join(MODELS, 'transformer.py')
TOKENIZER   = os.path.join(ROOT, 'ztlearn', 'utils', 'tokenizer.py')
OLD_MODELS  = {'__init__.py', 'decisions.py', 'gpt.py', 'sequential.py', 'trainer.py'}      # the files of ztlearn/dl/models/ at 5182212
STDLIB      = common.STDLIB
read        = common.read
whole_word  = common.whole_word


def docs():
    return {os.path.relpath(p, ROOT): read(p) for p in sorted(glob.glob(os.path.join(ROOT, 'docs', 'source', '**', '*.rst'), recursive = True))}


def new_model_files():
    """ the files of ztlearn/dl/models/ that did not exist at 5182212: transformer.py and any module the implementer adds for a shared token choice """
    return sorted(p for p in glob.glob(os.path.join(MODELS, '*.py')) if os.path.basename(p) not in OLD_MODELS)


# ------------------------------------------------------------------ the scanner (the rules of FEAT-007 AC-15, as in FEAT-012 to FEAT-014)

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


def test_ac11_the_new_files_exist():
    """AC-11 / section 6: transformer/encoder_decoder.py and models/transformer.py exist."""
    assert os.path.isfile(ENC_DEC), ENC_DEC + ' does not exist'
    assert os.path.isfile(TRANSFORMER), TRANSFORMER + ' does not exist'


def scanned_files():
    return [ENC_DEC, TRANSFORMER, TOKENIZER] + [p for p in new_model_files() if p != TRANSFORMER]


def test_ac11_the_new_files_follow_the_rules_and_do_not_ask_about_the_backend_or_the_mode():
    """AC-11 / sections 3 and 6: encoder_decoder.py, models/transformer.py, every other new module of models/ and the whole of
    utils/tokenizer.py exist, import neither numpy nor torch, have no in-place write (no augmented assignment of any kind, no subscript
    assignment, no out=), no .T attribute, no array-method call outside B, a standard-library module or a literal, and contain none of
    get_backend, set_backend, get_differentiation, set_differentiation, get_auto_engine, autodiff, ZTLEARN_BACKEND, ZTLEARN_DIFF."""
    for path in scanned_files():
        assert os.path.isfile(path), path + ' does not exist'
        text = read(path)
        assert rule_problems(ast.parse(text)) == [], path
        for word in FORBIDDEN_WORDS:
            assert word not in text, '{} contains {}'.format(path, word)


def test_ac11_the_layer_and_the_model_do_not_import_the_optimizers_or_the_tape():
    """AC-11: the layer file does not import ztlearn.optimizers, ztlearn.dl.models or ztlearn.autodiff and does not mention OptimizationFunction
    (layers do not hold optimizers); the new model files do not import ztlearn.autodiff or ztlearn.differentiation (the engines are
    reached through Trainer only)."""
    text = read(ENC_DEC)
    assert 'OptimizationFunction' not in text and not re.search(r'(from|import)\s+[\w\.]*(optimizers|models|autodiff)\b', text)
    for path in new_model_files():
        assert not re.search(r'(from|import)\s+[\w\.]*(autodiff|differentiation)\b', read(path)), path


def test_ac11_the_model_calls_top_k_count_and_does_not_define_it():
    """AC-11 / section 4: the new model files call top_k_count (the integer decision of models/decisions.py, which is proved by FEAT-007) and
    neither they nor the tokenizer define top_k_count or context_start (the decision is called, not repeated); gpt.py still defines neither
    (it calls them)."""
    assert os.path.isfile(TRANSFORMER), TRANSFORMER + ' does not exist'
    called, defined = set(), set()
    for path in new_model_files():
        for node in ast.walk(ast.parse(read(path))):
            if isinstance(node, ast.Call):
                f = node.func
                called.add(f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None)
            if isinstance(node, ast.FunctionDef):
                defined.add(node.name)
    assert 'top_k_count' in called, sorted(n for n in called if n)
    assert not defined & {'top_k_count', 'context_start'}, defined
    for name in ('top_k_count', 'context_start'):
        assert name not in {n.name for n in ast.parse(read(TOKENIZER)).body if isinstance(n, ast.FunctionDef)}


# ------------------------------------------------------------------ exports

def test_ac11_each_file_defines_its_name_at_the_top_level_and_the_packages_export_it():
    """AC-11 / section 4 (Exports): encoder_decoder.py defines EncoderDecoder, models/transformer.py defines Transformer and tokenizer.py defines
    seq2seq_pairs, each at module level; transformer/__init__.py and layers/__init__.py import EncoderDecoder, models/__init__.py imports
    Transformer, utils/__init__.py imports seq2seq_pairs, and the __all__ of ztlearn.utils names it (explicit imports, no star import)."""
    assert 'EncoderDecoder' in [n.name for n in ast.parse(read(ENC_DEC)).body if isinstance(n, ast.ClassDef)]
    assert 'Transformer' in [n.name for n in ast.parse(read(TRANSFORMER)).body if isinstance(n, ast.ClassDef)]
    assert 'seq2seq_pairs' in [n.name for n in ast.parse(read(TOKENIZER)).body if isinstance(n, ast.FunctionDef)]
    for init, name in ((os.path.join(LAYERS, 'transformer', '__init__.py'), 'EncoderDecoder'), (os.path.join(LAYERS, '__init__.py'), 'EncoderDecoder'),
                       (os.path.join(MODELS, '__init__.py'), 'Transformer'), (os.path.join(ROOT, 'ztlearn', 'utils', '__init__.py'), 'seq2seq_pairs')):
        imported = [a.name for n in ast.walk(ast.parse(read(init))) if isinstance(n, ast.ImportFrom) for a in n.names]
        assert name in imported, '{} does not import {}'.format(init, name)
    import ztlearn.utils as utils
    assert 'seq2seq_pairs' in utils.__all__


# ------------------------------------------------------------------ docstrings

LINK = r'https?://(www\.)?arxiv\.org/(abs|pdf)/1706\.03762'


def test_ac11_the_encoder_decoder_docstring_describes_the_structure_and_cites_vaswani():
    """AC-11 / section 4: the docstring of EncoderDecoder names the sublayers (source_embedding, source_positions, encoder_1, encoder_norm,
    target_embedding, target_positions, decoder_1), says what encode, decode and forward do and that the input is the S source tokens followed
    by the decoder input tokens, that the encoder is not causal and the decoder is, names positional and normalization, and cites Vaswani et al.,
    2017 with a link."""
    from ztlearn.dl.layers import EncoderDecoder
    doc = inspect.getdoc(EncoderDecoder) or ''
    assert len(doc) >= 500, len(doc)
    for word in ('source_embedding', 'source_positions', 'encoder_norm', 'target_embedding', 'target_positions', 'encode', 'decode', 'forward', 'backward',
                 'causal', 'positional', 'normalization', 'memory', 'source_length'):
        assert whole_word(word).search(doc), word
    assert re.search(r'encoder_1|encoder_n|encoder_i', doc) and re.search(r'decoder_1|decoder_n|decoder_i', doc)
    assert 'Vaswani' in doc and '2017' in doc and re.search(LINK, doc), 'no citation of Vaswani et al., 2017 with a link'


def test_ac11_the_transformer_docstring_describes_the_layers_and_cites_vaswani():
    """AC-11 / section 4: the docstring of Transformer names its three layers (EncoderDecoder, the final normalisation, Dense), the logits it
    outputs and the default loss, the loss summed over the target positions, the input array of S + T tokens, translate and seq2seq_pairs,
    and cites Vaswani et al., 2017 with a link."""
    from ztlearn.dl.models import Transformer
    doc = inspect.getdoc(Transformer) or ''
    assert len(doc) >= 400, len(doc)
    for word in ('EncoderDecoder', 'Dense', 'translate', 'seq2seq_pairs', 'logits', 'sparse_categorical_crossentropy'):
        assert whole_word(word).search(doc), word
    assert 'Vaswani' in doc and '2017' in doc and re.search(LINK, doc), 'no citation of Vaswani et al., 2017 with a link'


def test_ac11_translate_and_seq2seq_pairs_have_docstrings_that_name_their_arguments():
    """AC-11 / section 4: translate and seq2seq_pairs have docstrings that name each of their arguments (source, start_token, max_new_tokens,
    temperature, top_k; source, target, start_token), and the docstring of seq2seq_pairs names what is returned (inputs and labels)."""
    from ztlearn.dl.models import Transformer
    from ztlearn.utils import seq2seq_pairs
    doc = inspect.getdoc(Transformer.translate) or ''
    for word in ('source', 'start_token', 'max_new_tokens', 'temperature', 'top_k'):
        assert whole_word(word).search(doc), 'translate: ' + word
    doc =inspect.getdoc(seq2seq_pairs) or ''
    for word in ('source', 'target', 'start_token', 'inputs', 'labels'):
        assert whole_word(word).search(doc), 'seq2seq_pairs: ' + word


# ------------------------------------------------------------------ import rules and version

def test_ac11_importing_and_running_the_new_classes_on_numpy_does_not_import_torch():
    """AC-11 / import rules: on the numpy backend `import ztlearn`, the construction, forward, backward, translate and seq2seq_pairs of the new
    classes do not import torch (fresh interpreter)."""
    code = ('import sys, numpy as np, ztlearn\n'
            'from ztlearn.dl.models import Transformer\n'
            'from ztlearn.utils import seq2seq_pairs\n'
            'm = Transformer(6, 6, 3, 3, 8, 1, 2); m.compile(optimizer = "adam")\n'
            'x, y = seq2seq_pairs(np.ones((4, 3), dtype = np.int64), np.ones((4, 3), dtype = np.int64), 5)\n'
            'assert x.shape == (4, 6)\n'
            'print(m.train_on_batch(x, y, 0, 1, 4)[0] > 0)\n'
            'assert m.translate(x[:, :3], 5).shape == (4, 3)\n'
            'assert "torch" not in sys.modules\n')
    proc = common.run([sys.executable, '-c', code], timeout = 300)
    assert proc.returncode == 0, proc.stderr[-2000:]


def test_ac11_the_version_is_unchanged():
    """AC-11 / section 3: the version is well formed (the string is the dotted VERSION, VERSION is three ints) and at least 2.0.0; the exact release is checked by REL-001."""
    from ztlearn.__version__ import VERSION, __version__ as version_string
    assert len(VERSION) == 3 and all(type(part) is int for part in VERSION)
    assert version_string == '.'.join(map(str, VERSION))
    assert tuple(VERSION) >= (2, 0, 0)


# ------------------------------------------------------------------ docs

def test_ac11_the_docs_name_the_layer_the_model_translate_the_helper_and_the_example():
    """AC-11 / FR-07: .rst pages under docs/source/ name EncoderDecoder, Transformer, translate, seq2seq_pairs and the example
    seq2seq_transformer.py (whole words)."""
    pages = docs().values()
    assert pages
    for pattern, label in ((whole_word('EncoderDecoder'), 'EncoderDecoder'), (whole_word('Transformer'), 'Transformer'), (whole_word('translate'), 'translate'),
                           (whole_word('seq2seq_pairs'), 'seq2seq_pairs'), (re.compile(r'seq2seq_transformer\.py'), 'seq2seq_transformer.py')):
        assert any(pattern.search(t) for t in pages), label + ' is not named in docs/source/'


def test_ac11_the_docs_describe_the_input_array_and_the_decoding():
    """AC-11 / FR-07: some page names Transformer together with translate and seq2seq_pairs; some page names EncoderDecoder together with
    encode and decode and the words 'source' and 'target'; the docs still name TransformerBlock, DecoderBlock and CrossAttention (nothing was
    removed)."""
    pages = list(docs().values())
    assert any(whole_word('Transformer').search(t) and whole_word('translate').search(t) and whole_word('seq2seq_pairs').search(t) for t in pages)
    assert any(whole_word('EncoderDecoder').search(t) and whole_word('encode').search(t) and whole_word('decode').search(t)
               and re.search(r'\bsource\b', t) and re.search(r'\btarget\b', t) for t in pages)
    for name in ('TransformerBlock', 'DecoderBlock', 'CrossAttention'):
        assert any(whole_word(name).search(t) for t in pages), name
