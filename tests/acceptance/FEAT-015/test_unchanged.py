# -*- coding: utf-8 -*-
"""FEAT-015 AC-10: unchanged. gpt.py, decisions.py, sequential.py, trainer.py and every layer file of layers/attention/ and layers/transformer/
that existed at commit 5182212 (the __init__.py files excluded: they gain lines) are byte-identical (stored sha256, files_5182212.json); the
outputs, input gradients and parameter gradients of TransformerBlock, DecoderBlock and CrossAttention, and the logits, loss, gradients and greedy
tokens of four GPT configurations, equal values stored from 5182212 (gen_stored.py; numpy, float64, manual, weights from the closed formula)
within 1e-12 and in auto mode within 1e-10; the functions of tokenizer.py that existed give the results stored from 5182212 (CharTokenizer,
next_token_pairs, perplexity); no public name of ztlearn.dl.layers, ztlearn.dl.layers.transformer, ztlearn.dl.models or ztlearn.utils.__all__
was removed (names added later are tolerated); both backend __all__ lists equal the stored lists. This is the only place that pins files by
digest: the files the spec names. Nothing here says that no other file changed (V-02 is a reading criterion)."""

import hashlib
import importlib
import json
import os

import numpy as np
import pytest

import f15common as common

HERE = common.HERE
ROOT = common.ROOT
ATOL = 1e-12


def stored(name):
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)


FILES  = stored('files_5182212.json')
LAYERS = stored('layers_5182212.json')
GPTS   = stored('default_5182212.json')
TOKENS = stored('tokenizer_5182212.json')


def test_ac10_the_stored_data_is_that_of_5182212():
    """AC-10 (data): thirteen digests (64 hex characters; the nine layer files and the four model files), five layer cases and four GPT cases
    with a finite output / logits, one gradient per parameter name, and the weight file arrays of every GPT case."""
    assert len(FILES) == 13 and all(len(v) == 64 for v in FILES.values())
    assert {'ztlearn/dl/models/gpt.py', 'ztlearn/dl/models/decisions.py', 'ztlearn/dl/models/sequential.py', 'ztlearn/dl/models/trainer.py'} <= set(FILES)
    assert sorted(LAYERS['cases']) == sorted(common.LAYER_CASES)
    for rec in LAYERS['cases'].values():
        assert np.all(np.isfinite(rec['output'])) and sorted(rec['grads']) == sorted(n.split('/', 1)[1] for n in rec['names'])
    assert sorted(GPTS['cases']) == sorted(common.GPT_CASES)
    for name, rec in GPTS['cases'].items():
        assert np.array(rec['logits']).shape == (3, 4, 5) and np.isfinite(rec['loss']) and sorted(rec['grads']) == sorted(rec['names'])
        assert '__ztlearn__/format' in rec['weight_keys'] and np.array(rec['greedy']).shape == (2, 8)


# Listed files that a later task changes on purpose, with the human's approval at that task's Gate A (the file is re-locked); an approved later task
# adds its names here. FEAT-017: trainer.py (the log argument of fit and evaluate). REFAC-011: gpt.py (greedy and sample call choice.py).
# FEAT-016: multihead.py, cross.py, block.py, decoder.py (an optional mask argument of forward).
LATER_CHANGES = ['ztlearn/dl/models/trainer.py', 'ztlearn/dl/models/gpt.py', 'ztlearn/dl/layers/attention/multihead.py', 'ztlearn/dl/layers/attention/cross.py', 'ztlearn/dl/layers/transformer/block.py', 'ztlearn/dl/layers/transformer/decoder.py']


@pytest.mark.parametrize('path', sorted(FILES))
def test_ac10_the_listed_files_are_byte_identical_to_5182212(path):
    """AC-10 / section 6: the file has the sha256 it has at 5182212 (the new classes are written in new files and use the existing ones
    without changing them)."""
    if path in LATER_CHANGES:
        assert os.path.isfile(os.path.join(ROOT, path)), path
        return
    with open(os.path.join(ROOT, path), 'rb') as f:
        assert hashlib.sha256(f.read()).hexdigest() == FILES[path], path


@pytest.mark.parametrize('case', sorted(LAYERS['cases']))
def test_ac10_layer_outputs_and_gradients_equal_the_stored_values(case):
    """AC-10: TransformerBlock (layer norm causal; rms non-causal with units), DecoderBlock (two settings) and CrossAttention give the stored
    parameter names, output, input gradient(s) and parameter gradients within 1e-12 (numpy, float64, manual)."""
    rec = LAYERS['cases'][case]
    common.setup('numpy', 'manual', 'float64')
    layer, inputs = common.build_stored_layer(case)
    assert [p.name for p in layer.parameters()] == rec['names']
    assert all(np.allclose(a, b, rtol = 0, atol = 0) for a, b in zip(inputs, rec['inputs']))
    out, dx, grads = common.stored_pass(layer, inputs, np.array(rec['upstream']))
    common.assert_close(out, np.array(rec['output']), ATOL, 'output')
    assert len(dx) == len(rec['input_gradients'])
    for got, want in zip(dx, rec['input_gradients']):
        common.assert_close(got, np.array(want), ATOL, 'input gradient')
    assert sorted(grads) == sorted(rec['grads'])
    for name, want in rec['grads'].items():
        common.assert_close(grads[name], np.array(want), ATOL, name)


def build_gpt(case):
    from ztlearn.dl.models import GPT
    common.setup('numpy', 'manual', 'float64')
    model = GPT(**dict(GPTS['sizes'], **GPTS['cases'][case]['kwargs']))
    model.compile(optimizer = common.optimizer())
    common.set_formula(model)
    return model


@pytest.mark.parametrize('case', sorted(GPTS['cases']))
def test_ac10_gpt_names_logits_loss_gradients_and_greedy_tokens_equal_the_stored_values(case):
    """AC-10: from weights set by the formula, the parameter names (in order), the logits, the loss of one batch, every parameter gradient
    (numpy, float64, manual) and the greedy tokens of generate of the four GPT configurations equal the values stored from 5182212 within 1e-12
    (tokens exactly)."""
    rec   = GPTS['cases'][case]
    model = build_gpt(case)
    assert [p.name for p in model.parameters()] == rec['names']
    x, y = common.gpt_tokens(GPTS['sizes']['vocab_size'], GPTS['sizes']['max_length'])
    common.assert_close(model.forward(np.array(x, dtype = np.int64), training = False), np.array(rec['logits']), ATOL, 'logits')
    loss, grads = common.int_grads(model, x, y)
    assert abs(loss - rec['loss']) <= ATOL, (loss, rec['loss'])
    assert sorted(grads) == sorted(rec['grads'])
    for name, want in rec['grads'].items():
        common.assert_close(grads[name], np.array(want), ATOL, name)
    assert model.generate([[1, 2], [3, 0]], 6, temperature = 0).tolist() == rec['greedy']


@pytest.mark.parametrize('case', sorted(GPTS['cases']))
def test_ac10_auto_mode_gives_the_stored_gpt_gradients_too(case):
    """AC-10: in auto mode the loss and gradients of the four GPT configurations equal the values stored from the manual run at 5182212 within 1e-10."""
    rec   = GPTS['cases'][case]
    model = build_gpt(case)
    common.setup('numpy', 'auto', 'float64')
    x, y = common.gpt_tokens(GPTS['sizes']['vocab_size'], GPTS['sizes']['max_length'])
    loss, grads = common.int_grads(model, x, y)
    assert abs(loss - rec['loss']) <= 1e-10
    for name, want in rec['grads'].items():
        common.assert_close(grads[name], np.array(want), 1e-10, name)


@pytest.mark.parametrize('case', sorted(GPTS['cases']))
def test_ac10_the_weight_file_of_a_gpt_has_the_stored_array_names(case, tmp_path):
    """AC-10: save_weights of each GPT configuration writes exactly the array names stored from 5182212 (weight files of existing models are unaffected)."""
    model = build_gpt(case)
    path  = model.save_weights(str(tmp_path / 'w'))
    with np.load(path, allow_pickle = False) as saved:
        assert sorted(saved.files) == GPTS['cases'][case]['weight_keys']


# ------------------------------------------------------------------ tokenizer.py

def outcome(fn):
    try:
        return {'value': fn()}
    except Exception as error:
        return {'error': type(error).__name__}


def lists(value):
    return value.tolist() if hasattr(value, 'tolist') else value


def test_ac10_the_tokenizer_functions_that_existed_give_the_stored_results():
    """AC-10 / section 6: CharTokenizer (chars, vocab_size, encode, decode, the error for an unknown character, an id out of range, an empty
    text and a text that is not a str), next_token_pairs (six window / step settings, including the two that raise) and perplexity (values, a
    list, a huge loss, a bad length, nan) give the results stored from 5182212, with the same kind of error."""
    from ztlearn.utils import CharTokenizer, next_token_pairs, perplexity
    common.setup('numpy', 'manual', 'float32')
    text  = 'the quick brown fox, the lazy dog'
    token = CharTokenizer(text)
    seq   = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7]
    assert token.chars == TOKENS['chars'] and token.vocab_size == TOKENS['vocab_size']
    assert token.encode('the dog') == TOKENS['encode'] and token.decode(token.encode('lazy fox')) == TOKENS['decode']
    assert outcome(lambda: token.encode('Q')) == TOKENS['unknown_character'] and outcome(lambda: token.decode([999])) == TOKENS['bad_id']
    assert outcome(lambda: CharTokenizer('')) == TOKENS['empty'] and outcome(lambda: CharTokenizer(5)) == TOKENS['not_text']
    for key, want in TOKENS['pairs'].items():
        l, s = (int(v) for v in key.split('-'))
        assert outcome(lambda l = l, s = s: [lists(a) for a in next_token_pairs(seq, l, s)]) == want, key
    p = TOKENS['perplexity']
    assert perplexity(0.0) == p['0'] and abs(perplexity(float(np.log(4.0))) - p['log4']) <= 1e-12
    assert abs(perplexity(64 * float(np.log(10.0)), 64) - p['len64']) <= 1e-9 and perplexity([0.0, 1.0], 1) == p['list']
    assert perplexity(1e6) == p['big'] and outcome(lambda: perplexity(1.0, 0)) == p['bad_length'] and outcome(lambda: perplexity(float('nan'))) == p['nan']


# ------------------------------------------------------------------ exports and backends

def test_ac10_no_public_name_of_the_packages_was_removed():
    """AC-10: every public name of ztlearn.dl.layers, ztlearn.dl.layers.transformer and ztlearn.dl.models, and every name of
    ztlearn.utils.__all__ stored from 5182212 is still present, in the same order for __all__ (names added by this task are tolerated)."""
    want = stored('exports_5182212.json')
    for module in ('ztlearn.dl.layers', 'ztlearn.dl.layers.transformer', 'ztlearn.dl.models'):
        now = {n for n in dir(importlib.import_module(module)) if not n.startswith('_')}
        assert not sorted(set(want[module]) - now), (module, sorted(set(want[module]) - now))
    import ztlearn.utils as utils
    old = want['ztlearn.utils.__all__']
    assert not set(old) - set(utils.__all__)
    assert [n for n in utils.__all__ if n in old] == old


def test_ac10_the_stored_all_lists_are_the_same_set_for_both_backends():
    """AC-10 (data): the stored __all__ lists (taken at 5182212) have 119 unique names for each backend, the same set."""
    lists_ = stored('backend_all_5182212.json')
    assert len(lists_['numpy']) == len(lists_['torch']) == len(set(lists_['numpy'])) == 119
    assert sorted(lists_['numpy']) == sorted(lists_['torch'])


@pytest.mark.parametrize('name', ['numpy', 'torch'])
def test_ac10_backend_all_lists_equal_the_stored_lists(name):
    """AC-10 / FR-08: the __all__ list of each backend equals the list stored at 5182212 exactly (same names, same order): no backend
    function is added."""
    common.need(name)
    module = importlib.import_module('ztlearn.backend.{}_backend'.format(name))
    assert list(module.__all__) == stored('backend_all_5182212.json')[name]
