# -*- coding: utf-8 -*-
"""FEAT-013 AC-04: the mode off is unchanged. Stored at commit 60c0b41 (gen_stored.py), numpy, float64, manual, every parameter set from the closed
formula f13common.formula_values: for MultiHeadAttention (causal, rotary off and on), PositionalEmbedding and PositionalEncoding the output,
attention_weights, input gradient and every parameter gradient; for four GPT configurations (positional learned, sinusoidal with rms, rotary,
rotary with experts and tie_weights) the parameter names, logits, loss, every parameter gradient and the array names of the weight file. The
current tree must give the same values within 1e-12 without start_cache(), after a start_cache() / stop_cache() pair and after a start_cache() /
forward / stop_cache() sequence. parameters(), buffers() and saved weight files are the same with the mode on and off."""

import json
import os

import numpy as np
import pytest

import f13common as common

HERE = common.HERE


def stored(name):
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)


LAYERS = stored('layers_60c0b41.json')
GPTS   = stored('default_60c0b41.json')
ATOL   = 1e-12
N, T, DIM = LAYERS['input_shape']
VARIANTS = ['off', 'pair', 'used']


def build_layer(case):
    if case == 'mha_causal':
        return common.make_mha(2, DIM, 6, causal = True, rotary = False)
    if case == 'mha_rotary_causal':
        return common.make_mha(2, DIM, 6, causal = True, rotary = True)
    return common.make_pos('learned' if case == 'posemb' else 'sinusoidal', DIM, 6, 4)


def layer_data():
    return common.formula_input((N, T, DIM), 0.3, 1.5), common.formula_input((N, T, DIM), 1.1)


def disturb(layer, variant):
    """ the mode off ('off'), a start_cache / stop_cache pair ('pair'), or a start_cache, two pieces and stop_cache ('used') """
    if variant == 'off':
        return
    layer.start_cache()
    if variant == 'used':
        other = common.arr(common.formula_input((N, 3, DIM), 2.0, 2.0))
        layer.forward(other[:, :2], False)
        layer.forward(other[:, 2:], False)
    layer.stop_cache()
    assert layer.cached_length is None


def test_ac04_the_stored_data_is_that_of_60c0b41():
    """AC-04 (data): four stored layer cases and four GPT cases; each has a finite output / logits, one gradient per parameter name (the
    encoding layer has none); the GPT cases list the array names of their weight file, which include dense_1 unless tie_weights."""
    assert sorted(LAYERS['cases']) == ['mha_causal', 'mha_rotary_causal', 'posemb', 'posenc']
    for rec in LAYERS['cases'].values():
        assert np.all(np.isfinite(rec['output'])) and sorted(rec['grads']) == sorted(n.split('/', 1)[1] for n in rec['names'])
    assert sorted(GPTS['cases']) == ['learned', 'rotary', 'rotary_experts_tied', 'sinusoidal_rms']
    for name, rec in GPTS['cases'].items():
        assert np.array(rec['logits']).shape == (3, 4, 5) and np.isfinite(rec['loss'])
        assert sorted(rec['grads']) == sorted(rec['names'])
        assert ('dense_1/weights' in rec['names']) == (name != 'rotary_experts_tied')
        assert '__ztlearn__/format' in rec['weight_keys']


@pytest.mark.parametrize('variant', VARIANTS)
@pytest.mark.parametrize('case', sorted(LAYERS['cases']))
def test_ac04_layer_outputs_and_gradients_equal_the_stored_values(case, variant):
    """AC-04 / FR-05: MultiHeadAttention (2 heads, causal, rotary off and on), PositionalEmbedding and PositionalEncoding give the stored
    output, attention_weights, input gradient and parameter gradients within 1e-12 (numpy, float64, manual) and the same parameter names,
    without start_cache(), after a start_cache() / stop_cache() pair, and after start_cache() / two forwards / stop_cache()."""
    rec = LAYERS['cases'][case]
    common.setup('numpy', 'manual', 'float64')
    layer = build_layer(case)
    assert [p.name for p in layer.parameters()] == rec['names']
    disturb(layer, variant)
    x, g = layer_data()
    out, dx, grads = common.manual_pass(layer, x, g)
    common.assert_close(out, np.array(rec['output']), ATOL, 'output')
    common.assert_close(dx, np.array(rec['input_gradient']), ATOL, 'dx')
    if 'attention_weights' in rec:
        common.assert_close(layer.attention_weights, np.array(rec['attention_weights']), ATOL, 'attention_weights')
    assert sorted(grads) == sorted(rec['grads'])
    for n, want in rec['grads'].items():
        common.assert_close(grads[n], np.array(want), ATOL, n)
    assert layer.cached_length is None


@pytest.mark.parametrize('case', ['mha_rotary_causal', 'posemb'])
def test_ac04_auto_mode_gives_the_stored_layer_gradients_too(case):
    """AC-04: in auto mode (numpy tape) the gradients of the layers, with a start_cache() / stop_cache() pair before, equal the stored
    manual ones within 1e-10."""
    from ztlearn import autodiff
    from ztlearn import backend as B
    rec = LAYERS['cases'][case]
    common.setup('numpy', 'auto', 'float64')
    layer = build_layer(case)
    disturb(layer, 'used')
    x, g = layer_data()
    params = layer.parameters()
    xv = autodiff.Variable(np.array(x, copy = True))
    with autodiff.record(params):
        out = layer.forward(xv, True)
        s   = B.sum(out * np.array(g))
    autodiff.backward(s, list(params) + [xv])
    common.assert_close(out.value, np.array(rec['output']), 1e-10, 'output')
    common.assert_close(xv.grad, np.array(rec['input_gradient']), 1e-10, 'dx')
    for p in params:
        common.assert_close(p.grad, np.array(rec['grads'][common.short(p)]), 1e-10, p.name)


def inputs():
    n, t, v = 3, GPTS['sizes']['max_length'], GPTS['sizes']['vocab_size']
    x = [[(3 * i + 2 * j + 1) % v for j in range(t)] for i in range(n)]
    y = [[(4 * i + 3 * j + 2) % v for j in range(t)] for i in range(n)]
    return np.array(x, dtype = np.int64), np.array(y, dtype = np.int64)


def build_gpt(case):
    common.setup('numpy', 'manual', 'float64')
    model = common.gpt_class()(**dict(GPTS['sizes'], **GPTS['cases'][case]['kwargs']))
    model.compile(optimizer = common.optimizer())
    common.set_formula(model)
    return model


def disturb_model(model, variant):
    """ the same three variants on every layer of the model that has the mode """
    layers = common.cache_layers(model)
    if variant == 'off':
        return layers
    for l in layers:
        l.start_cache()
    if variant == 'used':
        x, _ = inputs()
        model.forward(x[:, :3], False)
        model.forward(x[:, 3:], False)
    for l in layers:
        l.stop_cache()
    return layers


@pytest.mark.parametrize('variant', VARIANTS)
@pytest.mark.parametrize('case', sorted(GPTS['cases']))
def test_ac04_gpt_names_logits_loss_and_every_gradient_equal_the_stored_values(case, variant):
    """AC-04: from weights set by the formula, the parameter names (in order), the logits, the loss of one batch and every parameter
    gradient (numpy, float64, manual) of the four GPT configurations equal the values stored from 60c0b41 within 1e-12, without
    start_cache() and after the pair and the used sequence on every layer that has the mode; no layer is left in the mode."""
    rec   = GPTS['cases'][case]
    model = build_gpt(case)
    assert [p.name for p in model.parameters()] == rec['names']
    layers = disturb_model(model, variant)
    if variant != 'off':
        assert len(layers) == common.expected_cache_layers(case, GPTS['sizes'] | {'num_layers': 2}) and common.all_off(model)
    x, y = inputs()
    common.assert_close(model.forward(x, training = False), np.array(rec['logits']), ATOL, 'logits')
    loss, grads = common.int_grads(model, x, y)
    assert abs(loss - rec['loss']) <= ATOL, (loss, rec['loss'])
    assert sorted(grads) == sorted(rec['grads'])
    for name, want in rec['grads'].items():
        common.assert_close(grads[name], np.array(want), ATOL, name)


@pytest.mark.parametrize('case', sorted(GPTS['cases']))
def test_ac04_auto_mode_gives_the_stored_gpt_gradients_too(case):
    """AC-04: in auto mode the loss and gradients of the four GPT configurations, after a start / used / stop sequence, equal the values
    stored from the manual run at 60c0b41 within 1e-10."""
    rec   = GPTS['cases'][case]
    model = build_gpt(case)
    disturb_model(model, 'used')
    common.setup('numpy', 'auto', 'float64')
    x, y = inputs()
    loss, grads = common.int_grads(model, x, y)
    assert abs(loss - rec['loss']) <= 1e-10
    for name, want in rec['grads'].items():
        common.assert_close(grads[name], np.array(want), 1e-10, name)


@pytest.mark.parametrize('case', sorted(GPTS['cases']))
def test_ac04_parameters_buffers_and_weight_files_are_the_same_with_the_mode_on_and_off(case, tmp_path):
    """AC-04 / section 4: while the mode is on (every layer started and fed 3 + 1 positions) and with it off, parameters() lists the same
    names in the same order with equal values, every layer's buffers() has the same keys (and None or equal values), and save_weights
    writes a file with exactly the array names stored from 60c0b41 and equal arrays (nothing cached is saved); after load_weights of
    that file (the mode left on) the parameters equal the formula values."""
    rec    = GPTS['cases'][case]
    model  = build_gpt(case)
    off    = common.param_values(model)
    names  = [p.name for p in model.parameters()]
    buffers_off = {l.name: sorted(l.buffers()) for l in model.all_layers()}
    file_off = model.save_weights(str(tmp_path / 'off'))
    layers = common.cache_layers(model)
    assert layers, 'no layer has start_cache'
    for l in layers:
        l.start_cache()
    x, _ = inputs()
    model.forward(x[:, :3], False)
    model.forward(x[:, 3:], False)
    assert [p.name for p in model.parameters()] == names == rec['names']
    assert common.same_values(common.param_values(model), off)
    assert {l.name: sorted(l.buffers()) for l in model.all_layers()} == buffers_off
    file_on = model.save_weights(str(tmp_path / 'on'))
    with np.load(file_on, allow_pickle = False) as on, np.load(file_off, allow_pickle = False) as before:
        assert sorted(on.files) == sorted(before.files) == rec['weight_keys']
        for k in before.files:
            assert np.array_equal(on[k], before[k]), k
    common.seed_random(model, 5)
    model.load_weights(file_on)
    for p in model.parameters():
        common.assert_close(p.value, common.formula_values(p.name, tuple(p.value.shape)), ATOL, p.name)


@pytest.mark.parametrize('case', ['learned', 'rotary_experts_tied'])
def test_ac04_the_layers_and_names_of_the_models_are_those_of_60c0b41(case):
    """AC-04 / FR-08: the layer classes of the model in order are those of the GPT table (Embedding, the positional layer unless rotary, two
    blocks, the final norm, Dense or TiedDense): the task adds no layer to any model."""
    from ztlearn.dl import layers as L
    model = build_gpt(case)
    names = [type(l).__name__ for l in model.layers]
    pos   = [] if case == 'rotary_experts_tied' else ['PositionalEmbedding']
    last  = 'TiedDense' if case == 'rotary_experts_tied' else 'Dense'
    assert names == ['Embedding'] + pos + ['TransformerBlock', 'TransformerBlock', 'LayerNormalization', last], names
    assert L.TransformerBlock is not None
