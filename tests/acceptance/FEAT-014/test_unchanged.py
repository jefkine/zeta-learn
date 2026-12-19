# -*- coding: utf-8 -*-
"""FEAT-014 AC-09: unchanged. attention/functions.py, attention/multihead.py, transformer/block.py, layers/base.py and layers/containers.py are
byte-identical to commit 6b848b0 (stored sha256, files_6b848b0.json); the outputs, attention weights, input gradients and parameter gradients
of MultiHeadAttention and TransformerBlock, and the logits, loss and gradients of four GPT configurations, equal values stored from 6b848b0
(gen_stored.py; numpy, float64, manual, weights from the closed formula) within 1e-12 and in auto mode within 1e-10; both backend __all__ lists
equal the stored lists. This is the only place that pins files by digest: the five the spec names."""

import hashlib
import importlib
import json
import os

import numpy as np
import pytest

import f14common as common

HERE = common.HERE
ROOT = common.ROOT
ATOL = 1e-12


def stored(name):
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)


FILES  = stored('files_6b848b0.json')
LAYERS = stored('layers_6b848b0.json')
GPTS   = stored('default_6b848b0.json')


def test_ac09_the_stored_data_is_that_of_6b848b0():
    """AC-09 (data): five digests (64 hex characters), six layer cases and four GPT cases with a finite output / logits, one gradient per
    parameter name, and the weight file arrays of every GPT case."""
    assert sorted(FILES) == sorted(['ztlearn/dl/layers/attention/functions.py', 'ztlearn/dl/layers/attention/multihead.py',
                                    'ztlearn/dl/layers/transformer/block.py', 'ztlearn/dl/layers/base.py', 'ztlearn/dl/layers/containers.py'])
    assert all(len(v) == 64 for v in FILES.values())
    assert sorted(LAYERS['cases']) == sorted(common.LAYER_CASES)
    for rec in LAYERS['cases'].values():
        assert np.all(np.isfinite(rec['output'])) and sorted(rec['grads']) == sorted(n.split('/', 1)[1] for n in rec['names'])
    assert sorted(GPTS['cases']) == sorted(common.GPT_CASES)
    for name, rec in GPTS['cases'].items():
        assert np.array(rec['logits']).shape == (3, 4, 5) and np.isfinite(rec['loss']) and sorted(rec['grads']) == sorted(rec['names'])
        assert '__ztlearn__/format' in rec['weight_keys']


# Listed files that a later task changes on purpose, with the human's approval at that task's Gate A (the file is re-locked); an approved later task
# adds its names here. FEAT-016: multihead.py and block.py (an optional mask argument of forward).
LATER_CHANGES = ['ztlearn/dl/layers/attention/multihead.py', 'ztlearn/dl/layers/transformer/block.py']


@pytest.mark.parametrize('path', sorted(FILES))
def test_ac09_the_five_files_are_byte_identical_to_6b848b0(path):
    """AC-09 / section 6: the file has the sha256 it has at 6b848b0 (the new layers are written in new files and use the functions of
    attention/functions.py without changing them)."""
    if path in LATER_CHANGES:
        assert os.path.isfile(os.path.join(ROOT, path)), path
        return
    with open(os.path.join(ROOT, path), 'rb') as f:
        assert hashlib.sha256(f.read()).hexdigest() == FILES[path], path


@pytest.mark.parametrize('case', sorted(LAYERS['cases']))
def test_ac09_layer_outputs_and_gradients_equal_the_stored_values(case):
    """AC-09 / FR-07: MultiHeadAttention (plain, causal, rotary) and TransformerBlock (layer norm, rms with rotary, non-causal with units) give
    the stored parameter names, output, attention_weights (attention layers), input gradient and parameter gradients within 1e-12."""
    rec = LAYERS['cases'][case]
    common.setup('numpy', 'manual', 'float64')
    layer = common.build_single(case)
    assert [p.name for p in layer.parameters()] == rec['names']
    n, t, d = LAYERS['input_shape']
    x = common.formula_input((n, t, d), 0.3, 1.5)
    g = common.formula_input((n, t, d), 1.1)
    out, dx, grads = common.single_pass(layer, x, g)
    common.assert_close(out, np.array(rec['output']), ATOL, 'output')
    common.assert_close(dx, np.array(rec['input_gradient']), ATOL, 'dx')
    if 'attention_weights' in rec:
        common.assert_close(layer.attention_weights, np.array(rec['attention_weights']), ATOL, 'attention_weights')
    assert sorted(grads) == sorted(rec['grads'])
    for name, want in rec['grads'].items():
        common.assert_close(grads[name], np.array(want), ATOL, name)


@pytest.mark.parametrize('case', ['mha_rotary_causal', 'block_rms_rotary'])
def test_ac09_auto_mode_gives_the_stored_layer_gradients_too(case):
    """AC-09: in auto mode (numpy tape) the gradients of MultiHeadAttention with rotary and of the rms TransformerBlock equal the stored
    manual ones within 1e-10."""
    from ztlearn import autodiff
    from ztlearn import backend as B
    rec = LAYERS['cases'][case]
    common.setup('numpy', 'auto', 'float64')
    layer = common.build_single(case)
    n, t, d = LAYERS['input_shape']
    x = common.formula_input((n, t, d), 0.3, 1.5)
    g = common.formula_input((n, t, d), 1.1)
    params = layer.parameters()
    xv = autodiff.Variable(np.array(x, copy = True))
    with autodiff.record(params):
        out = layer.forward(xv, True)
        s   = B.sum(out * np.array(g))
    autodiff.backward(s, list(params) + [xv])
    common.assert_close(out.value, np.array(rec['output']), 1e-10, 'output')
    common.assert_close(xv.grad, np.array(rec['input_gradient']), 1e-10, 'dx')
    for p in params:
        common.assert_close(p.grad, np.array(rec['grads'][common.short(layer, p)]), 1e-10, p.name)


def build_gpt(case):
    from ztlearn.dl.models import GPT
    common.setup('numpy', 'manual', 'float64')
    model = GPT(**dict(GPTS['sizes'], **GPTS['cases'][case]['kwargs']))
    model.compile(optimizer = common.optimizer())
    common.set_formula(model)
    return model


@pytest.mark.parametrize('case', sorted(GPTS['cases']))
def test_ac09_gpt_names_logits_loss_and_every_gradient_equal_the_stored_values(case):
    """AC-09: from weights set by the formula, the parameter names (in order), the logits, the loss of one batch and every parameter gradient
    (numpy, float64, manual) of the four GPT configurations equal the values stored from 6b848b0 within 1e-12, and the weight file has
    the stored array names."""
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


@pytest.mark.parametrize('case', sorted(GPTS['cases']))
def test_ac09_auto_mode_gives_the_stored_gpt_gradients_too(case):
    """AC-09: in auto mode the loss and gradients of the four GPT configurations equal the values stored from the manual run at 6b848b0
    within 1e-10."""
    rec   = GPTS['cases'][case]
    model = build_gpt(case)
    common.setup('numpy', 'auto', 'float64')
    x, y = common.gpt_tokens(GPTS['sizes']['vocab_size'], GPTS['sizes']['max_length'])
    loss, grads = common.int_grads(model, x, y)
    assert abs(loss - rec['loss']) <= 1e-10
    for name, want in rec['grads'].items():
        common.assert_close(grads[name], np.array(want), 1e-10, name)


@pytest.mark.parametrize('case', sorted(GPTS['cases']))
def test_ac09_the_weight_file_of_a_gpt_has_the_stored_array_names(case, tmp_path):
    """AC-09: save_weights of each GPT configuration writes exactly the array names stored from 6b848b0 (weight files of existing models are
    unaffected)."""
    model = build_gpt(case)
    path  = model.save_weights(str(tmp_path / 'w'))
    with np.load(path, allow_pickle = False) as saved:
        assert sorted(saved.files) == GPTS['cases'][case]['weight_keys']


def test_ac09_the_stored_all_lists_are_the_same_set_for_both_backends():
    """AC-09 (data): the stored __all__ lists (taken at 6b848b0) have 119 unique names for each backend, the same set."""
    lists = stored('backend_all_6b848b0.json')
    assert len(lists['numpy']) == len(lists['torch']) == len(set(lists['numpy'])) == 119
    assert sorted(lists['numpy']) == sorted(lists['torch'])


@pytest.mark.parametrize('name', ['numpy', 'torch'])
def test_ac09_backend_all_lists_equal_the_stored_lists(name):
    """AC-09 / FR-07: the __all__ list of each backend equals the list stored at 6b848b0 exactly (same names, same order): no backend
    function is added."""
    common.need(name)
    module = importlib.import_module('ztlearn.backend.{}_backend'.format(name))
    assert list(module.__all__) == stored('backend_all_6b848b0.json')[name]
