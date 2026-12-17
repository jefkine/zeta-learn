# -*- coding: utf-8 -*-
"""FEAT-012 AC-07: a rotary GPT equals a Sequential assembled by the test from the layers of spec section 4 (Embedding, the blocks with
rotary = True and no positional layer, the final norm, Dense or TiedDense): same logits and gradients within 1e-10 for both normalizations,
with experts and with tie_weights, on both backends; manual and auto agree within 1e-8 and torch agrees with numpy within 1e-8.
Weights are seeded numpy values keyed by the parameter name (f12common.seed_random), so every configuration has the same values."""

import numpy as np
import pytest

import f12common as common

MODEL_SEED, MODEL_SCALE = 7, 0.8
EXPERTS = 4
# (normalization, num_experts, expert_top_k, tie)
VARIANTS    = [('layer', None, None, False), ('rms', None, None, False), ('layer', None, None, True), ('rms', EXPERTS, 2, False),
               ('layer', EXPERTS, None, True)]
VARIANT_IDS = ['layer', 'rms', 'layer-tied', 'rms-experts-top2', 'layer-experts-tied']


def gpt(backend_name, mode, variant, positional = 'rotary'):
    norm, experts, top_k, tie = variant
    common.setup(backend_name, mode, 'float64')
    model = common.gpt_class()(normalization = norm, positional = positional, num_experts = experts, expert_top_k = top_k, tie_weights = tie,
                               **common.EQ)
    model.compile(optimizer = common.optimizer())
    common.seed_random(model, MODEL_SEED, MODEL_SCALE)
    return model


def hand(backend_name, mode, variant, positional = 'rotary'):
    norm, experts, top_k, tie = variant
    common.setup(backend_name, mode, 'float64')
    model = common.by_hand(normalization = norm, positional = positional, num_experts = experts, expert_top_k = top_k, tie = tie, **common.EQ)
    model.compile(loss = 'sparse_categorical_crossentropy', optimizer = common.optimizer())
    common.seed_random(model, MODEL_SEED, MODEL_SCALE)
    return model


def batch():
    return common.tokens_np(4, 5, 7, seed = 4), common.tokens_np(4, 5, 7, seed = 5)


def grads_of(maker, backend_name, mode, variant):
    model = maker(backend_name, mode, variant)
    x, y  = batch()
    return common.int_grads(model, x, y)


@pytest.mark.parametrize('variant', VARIANTS, ids = VARIANT_IDS)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac07_a_rotary_gpt_equals_the_hand_assembled_sequential_in_logits_and_gradients(backend_name, variant):
    """AC-07: from the same weights a GPT with positional = 'rotary' and the Sequential assembled here (Embedding, blocks with rotary = True,
    final norm, Dense / TiedDense, no positional layer) give the same logits and the same loss and parameter gradients within 1e-10
    (float64); the layer classes and parameter names are the same, and the blocks of both have rotary True."""
    a, b = gpt(backend_name, 'manual', variant), hand(backend_name, 'manual', variant)
    assert [type(l) for l in a.layers] == [type(l) for l in b.layers]
    assert [p.name for p in a.parameters()] == [p.name for p in b.parameters()]
    assert all(l.rotary for l in a.layers if type(l).__name__ == 'TransformerBlock') and all(l.rotary for l in b.layers if type(l).__name__ == 'TransformerBlock')
    x, y = batch()
    common.assert_close(a.forward(x), common.to_np(b.forward(x)), 1e-10, 'logits')
    la, ga = common.int_grads(a, x, y)
    lb, gb = common.int_grads(b, x, y)
    assert abs(la - lb) <= 1e-10
    assert sorted(ga) == sorted(gb) and ga
    for name in ga:
        common.assert_close(ga[name], gb[name], 1e-10, name)


@pytest.mark.parametrize('variant', VARIANTS[:2], ids = VARIANT_IDS[:2])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac07_the_rotary_model_is_a_different_function_from_the_other_schemes(backend_name, variant):
    """AC-07 (control): with the same weights the logits of the rotary model differ by more than 1e-3 from those of the same model without
    any positional information (assembled by hand, 'none') and from those of the 'sinusoidal' model."""
    x, _ = batch()
    rot  = common.to_np(gpt(backend_name, 'manual', variant).forward(x))
    none = common.to_np(hand(backend_name, 'manual', variant, 'none').forward(x))
    sinu = common.to_np(gpt(backend_name, 'manual', variant, 'sinusoidal').forward(x))
    assert np.abs(rot - none).max() > 1e-3 and np.abs(rot - sinu).max() > 1e-3


@pytest.mark.parametrize('variant', VARIANTS, ids = VARIANT_IDS)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac07_manual_and_auto_gradients_agree(backend_name, variant):
    """AC-07 / FR-02: for a rotary GPT the loss and every parameter gradient in manual and auto mode agree within 1e-8 on numpy and on
    torch (float64); the gradients are not all zero."""
    manual = grads_of(gpt, backend_name, 'manual', variant)
    auto   = grads_of(gpt, backend_name, 'auto', variant)
    assert abs(manual[0] - auto[0]) <= 1e-8
    assert sorted(manual[1]) == sorted(auto[1])
    for name in manual[1]:
        common.assert_close(auto[1][name], manual[1][name], 1e-8, name)
    assert any(np.any(g != 0) for g in manual[1].values())


@pytest.mark.parametrize('variant', VARIANTS, ids = VARIANT_IDS)
@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_ac07_torch_gradients_agree_with_numpy(mode, variant):
    """AC-07: the loss and gradients of a rotary GPT on torch (manual and auto) equal those on numpy (manual) within 1e-8 (float64)."""
    common.need('torch')
    want = grads_of(gpt, 'numpy', 'manual', variant)
    got  = grads_of(gpt, 'torch', mode, variant)
    assert abs(got[0] - want[0]) <= 1e-8
    assert sorted(got[1]) == sorted(want[1])
    for name in want[1]:
        common.assert_close(got[1][name], want[1][name], 1e-8, name)


@pytest.mark.parametrize('variant', VARIANTS, ids = VARIANT_IDS)
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac07_the_logits_agree_across_backends_and_modes(backend_name, mode, variant):
    """AC-07: the logits (float64) of every configuration equal those of numpy / manual within 1e-8."""
    x, _ = batch()
    want = common.to_np(gpt('numpy', 'manual', variant).forward(x))
    common.assert_close(gpt(backend_name, mode, variant).forward(x), want, 1e-8, 'logits')


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac07_the_attention_of_a_rotary_gpt_matches_the_numpy_formula_inside_the_model(backend_name, mode):
    """AC-07 / AC-02 in the model: the attention_weights of the first block of a rotary GPT equal the numpy formula applied to the
    attention sublayer's weights and to the output of the first block's norm_1 on the embedded tokens (the model has no positional layer),
    within 1e-10, in every configuration."""
    model = gpt(backend_name, mode, VARIANTS[0])
    x, _  = batch()
    from ztlearn import backend as B
    emb   = model.layers[0].forward(B.asarray(x, dtype = 'int64'), False)
    block = model.layers[1]
    h     = common.to_np(common.sublayer(block, 'norm_1').forward(emb, False))
    _, w, _ = common.attention_ref(h, common.param_arrays(common.attention_of(block)), 2, True, True)
    model.forward(x, training = False)
    common.assert_close(block.attention_weights, w, 1e-10, 'attention_weights')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac07_dropout_and_one_block_work_in_both_modes(backend_name):
    """AC-07 / spec section 8: a rotary GPT with dropout = 0.2 and num_layers = 1 gives a finite loss and finite gradients in manual and in
    auto mode, and predict (no dropout) is deterministic."""
    x, y = batch()
    for mode in ('manual', 'auto'):
        common.setup(backend_name, mode, 'float64')
        model = common.gpt_class()(positional = 'rotary', dropout = 0.2, **dict(common.EQ, num_layers = 1))
        model.compile(optimizer = common.optimizer())
        common.seed_random(model, MODEL_SEED, MODEL_SCALE)
        loss, grads = common.int_grads(model, x, y)
        assert np.isfinite(loss) and all(np.all(np.isfinite(g)) for g in grads.values())
        assert np.array_equal(common.to_np(model.predict(x)), common.to_np(model.predict(x)))
