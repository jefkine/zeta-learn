# -*- coding: utf-8 -*-
"""FEAT-012 AC-05: nothing changes without the rotation. Stored at commit ae180a0 (gen_stored.py), numpy, float64, manual, every parameter set
from the closed formula f12common.formula_values: for MultiHeadAttention and TransformerBlock (built without a rotary argument at that
commit) the output, attention_weights, input gradient and every parameter gradient; for three GPT configurations (positional 'learned' and
'sinusoidal') the parameter names, logits, loss and every parameter gradient, and the weight files that save_weights wrote. With rotary = False
(given or not) and with the two old positional values the current tree must give the same values within 1e-12."""

import json
import os

import numpy as np
import pytest

import f12common as common

HERE = common.HERE


def stored(name):
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)


LAYERS = stored('layers_ae180a0.json')
GPTS   = stored('default_ae180a0.json')
ATOL   = 1e-12
GIVEN  = [None, False]
GIVEN_IDS = ['not-given', 'explicit-false']
N, T, DIM = LAYERS['input_shape']


def build_layer(case, rotary):
    kwargs = LAYERS['cases'][case]['kwargs']
    if case.startswith('mha'):
        return common.make_mha(2, DIM, 6, rotary = rotary, **kwargs)
    return common.make_block(2, DIM, 6, rotary = rotary, **kwargs)


def layer_data():
    return common.formula_input((N, T, DIM), 0.3, 1.5), common.formula_input((N, T, DIM), 1.1)


def test_ac05_the_stored_data_is_that_of_ae180a0():
    """AC-05 (data): four stored layer cases and three GPT cases; each has a finite output, one gradient per parameter name; the GPT cases
    have dense_1 parameters, no tieddense name and (for 'learned') positionalembedding_1/weights; three weight files exist."""
    assert sorted(LAYERS['cases']) == ['block_layer_causal', 'block_rms_causal', 'mha_causal', 'mha_full']
    for rec in LAYERS['cases'].values():
        assert np.all(np.isfinite(rec['output'])) and sorted(rec['grads']) == sorted(n.split('/', 1)[1] for n in rec['names'])
    assert sorted(GPTS['cases']) == ['experts_learned', 'layer_learned', 'rms_sinusoidal']
    for name, rec in GPTS['cases'].items():
        assert np.array(rec['logits']).shape == (3, 4, 5) and np.isfinite(rec['loss'])
        assert sorted(rec['grads']) == sorted(rec['names']) and 'dense_1/weights' in rec['names']
        assert ('positionalembedding_1/weights' in rec['names']) == (name != 'rms_sinusoidal')
        assert os.path.isfile(os.path.join(HERE, 'weights_{}_ae180a0.npz'.format(name)))


@pytest.mark.parametrize('rotary', GIVEN, ids = GIVEN_IDS)
@pytest.mark.parametrize('case', sorted(LAYERS['cases']))
def test_ac05_layer_outputs_and_gradients_equal_the_stored_values(case, rotary):
    """AC-05 / FR-05: MultiHeadAttention (2 heads, causal and not) and TransformerBlock (layer and rms norm, causal), built with rotary not
    given and with rotary = False, give the stored output, attention_weights, input gradient and parameter gradients within 1e-12 (numpy,
    float64, manual), and the same parameter names."""
    rec = LAYERS['cases'][case]
    common.setup('numpy', 'manual', 'float64')
    layer = build_layer(case, rotary)
    assert [p.name for p in layer.parameters()] == rec['names']
    x, g = layer_data()
    out, dx, grads = common.manual_pass(layer, x, g)
    common.assert_close(out, np.array(rec['output']), ATOL, 'output')
    common.assert_close(layer.attention_weights, np.array(rec['attention_weights']), ATOL, 'attention_weights')
    common.assert_close(dx, np.array(rec['input_gradient']), ATOL, 'dx')
    assert sorted(grads) == sorted(rec['grads'])
    for n, want in rec['grads'].items():
        common.assert_close(grads[n], np.array(want), ATOL, n)


@pytest.mark.parametrize('case', sorted(LAYERS['cases']))
def test_ac05_auto_mode_gives_the_stored_layer_gradients_too(case):
    """AC-05: with rotary = False the automatic gradients of the layers equal the stored manual ones within 1e-10 (numpy)."""
    rec = LAYERS['cases'][case]
    common.setup('numpy', 'auto', 'float64')
    layer = build_layer(case, False)
    x, g = layer_data()
    out, dx, grads = common.auto_pass(layer, x, g, 'numpy')
    common.assert_close(out, np.array(rec['output']), 1e-10, 'output')
    common.assert_close(dx, np.array(rec['input_gradient']), 1e-10, 'dx')
    for n, want in rec['grads'].items():
        common.assert_close(grads[n], np.array(want), 1e-10, n)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac05_the_layers_on_torch_equal_the_stored_values(backend_name):
    """AC-05: on both backends (float64, manual) the unrotated block's output and gradients equal the stored values within 1e-10."""
    rec = LAYERS['cases']['block_layer_causal']
    common.setup(backend_name, 'manual', 'float64')
    layer = build_layer('block_layer_causal', False)
    x, g = layer_data()
    out, dx, grads = common.manual_pass(layer, x, g)
    common.assert_close(out, np.array(rec['output']), 1e-10, 'output')
    for n, want in rec['grads'].items():
        common.assert_close(grads[n], np.array(want), 1e-10, n)


def inputs():
    n, t, v = 3, GPTS['sizes']['max_length'], GPTS['sizes']['vocab_size']
    x = [[(3 * i + 2 * j + 1) % v for j in range(t)] for i in range(n)]
    y = [[(4 * i + 3 * j + 2) % v for j in range(t)] for i in range(n)]
    return np.array(x, dtype = np.int64), np.array(y, dtype = np.int64)


def build_gpt(case, **extra):
    common.setup('numpy', 'manual', 'float64')
    kwargs = dict(GPTS['sizes'], **GPTS['cases'][case]['kwargs'])
    kwargs.update(extra)
    model = common.gpt_class()(**kwargs)
    model.compile(optimizer = common.optimizer())
    return model


def weight_file(case):
    return os.path.join(HERE, 'weights_{}_ae180a0.npz'.format(case))


@pytest.mark.parametrize('case', sorted(GPTS['cases']))
def test_ac05_gpt_parameter_names_and_order_equal_the_stored_names(case):
    """AC-05 / FR-05: the parameter names of the old GPT configurations, in the order of parameters(), equal the names stored at ae180a0
    (the layers, their names and numbering are those of that commit)."""
    assert [p.name for p in build_gpt(case).parameters()] == GPTS['cases'][case]['names']


@pytest.mark.parametrize('case', sorted(GPTS['cases']))
def test_ac05_gpt_layers_are_those_of_ae180a0(case):
    """AC-05 / FR-05: the layer classes of the old GPT configurations are Embedding, the positional layer (PositionalEmbedding for learned,
    PositionalEncoding for sinusoidal), the blocks, the final norm and Dense; no block's attention has rotary True."""
    from ztlearn.dl import layers as L
    model = build_gpt(case)
    kw    = GPTS['cases'][case]['kwargs']
    pos   = L.PositionalEmbedding if kw['positional'] == 'learned' else L.PositionalEncoding
    norm  = L.LayerNormalization if kw['normalization'] == 'layer' else L.RMSNorm
    assert [type(l) for l in model.layers] == [L.Embedding, pos, L.TransformerBlock, L.TransformerBlock, norm, L.Dense]
    assert not [l for l in model.all_layers() if type(l).__name__ == 'MultiHeadAttention' and getattr(l, 'rotary', False)]


@pytest.mark.parametrize('case', sorted(GPTS['cases']))
def test_ac05_gpt_logits_loss_and_every_gradient_equal_the_stored_values(case):
    """AC-05: from weights set by the formula, the logits, the loss of one batch and every parameter gradient (numpy, float64, manual) of
    the old GPT configurations equal the values stored from ae180a0 within 1e-12."""
    rec   = GPTS['cases'][case]
    model = build_gpt(case)
    common.set_formula(model)
    x, y = inputs()
    common.assert_close(model.forward(x, training = False), np.array(rec['logits']), ATOL, 'logits')
    loss, grads = common.int_grads(model, x, y)
    assert abs(loss - rec['loss']) <= ATOL, (loss, rec['loss'])
    assert sorted(grads) == sorted(rec['grads'])
    for name, want in rec['grads'].items():
        common.assert_close(grads[name], np.array(want), ATOL, name)


@pytest.mark.parametrize('case', sorted(GPTS['cases']))
def test_ac05_auto_mode_gives_the_stored_gpt_gradients_too(case):
    """AC-05: in auto mode the old GPT configurations' loss and gradients equal the values stored from the manual run at ae180a0 within
    1e-10."""
    rec   = GPTS['cases'][case]
    model = build_gpt(case)
    common.setup('numpy', 'auto', 'float64')
    common.set_formula(model)
    x, y = inputs()
    loss, grads = common.int_grads(model, x, y)
    assert abs(loss - rec['loss']) <= 1e-10
    for name, want in rec['grads'].items():
        common.assert_close(grads[name], np.array(want), 1e-10, name)


@pytest.mark.parametrize('case', sorted(GPTS['cases']))
def test_ac05_a_weight_file_written_at_ae180a0_loads_and_gives_the_stored_logits(case):
    """AC-05: the .npz file that save_weights wrote at ae180a0 loads into a model of the same configuration (other weights) and the model
    then gives the stored logits within 1e-12; the parameters equal the formula values."""
    rec   = GPTS['cases'][case]
    model = build_gpt(case)
    common.seed_random(model, 5)
    model.load_weights(weight_file(case))
    x, _ = inputs()
    common.assert_close(model.forward(x, training = False), np.array(rec['logits']), ATOL, 'logits')
    for p in model.parameters():
        common.assert_close(p.value, common.formula_values(p.name, tuple(p.value.shape)), ATOL, p.name)


@pytest.mark.parametrize('case', sorted(GPTS['cases']))
def test_ac05_a_weight_file_written_now_has_the_keys_and_arrays_of_the_file_of_ae180a0(case, tmp_path):
    """AC-05: save_weights of the old configuration writes a file with exactly the array names of the file stored from ae180a0, with equal
    arrays."""
    model = build_gpt(case)
    common.set_formula(model)
    path = model.save_weights(str(tmp_path / 'w'))
    with np.load(path, allow_pickle = False) as now, np.load(weight_file(case), allow_pickle = False) as then:
        assert sorted(now.files) == sorted(then.files)
        for k in then.files:
            assert np.array_equal(now[k], then[k]), k


def test_ac05_the_old_positional_values_still_build_and_the_default_is_learned():
    """AC-05 / FR-04: GPT without the positional argument equals GPT(positional = 'learned') in layers and parameter names, and
    'sinusoidal' has no positional parameter."""
    common.setup('numpy', 'manual', 'float64')
    default, learned, sinus = common.make_gpt(), common.make_gpt(positional = 'learned'), common.make_gpt(positional = 'sinusoidal')
    assert [type(l) for l in default.layers] == [type(l) for l in learned.layers]
    assert [p.name for p in default.parameters()] == [p.name for p in learned.parameters()]
    assert 'positionalembedding_1/weights' not in [p.name for p in sinus.parameters()]
    assert common.parameter_count(learned) - common.parameter_count(sinus) == 8 * 16
