# -*- coding: utf-8 -*-
"""FEAT-013 AC-05: the whole model, incremental. For a GPT with each positional value (and with experts and tie_weights), after start_cache() on
every layer of all_layers() that has it, feeding a sequence in pieces gives logits for the new positions equal to those of a full forward within
1e-10 (float64), on both backends and in both modes (manual and auto). The attention layers nested in the blocks are reached through
all_layers(); the tests check that the number of layers that have the mode is the number of blocks plus the positional layer (none for rotary),
so that a model without any started layer cannot pass by accident."""

import numpy as np
import pytest

import f13common as common

ATOL = 1e-10
BASE = common.WHOLE
T    = BASE['max_length']
CUTS = {'whole': [8], 'singles': [1] * 8, 'uneven': [3, 1, 4], 'first_one': [1, 7], 'halves': [4, 4]}


def start_all(model):
    layers = common.cache_layers(model)
    for l in layers:
        l.start_cache()
    return layers


def run_pieces(model, x, cuts, layers):
    """ feed x (numpy ints) in pieces through model.forward; every started layer counts the positions; returns the logits (numpy) """
    out, seen = [], 0
    for c in cuts:
        out.append(common.to_np(model.forward(common.tok(x[:, seen:seen + c]), False)))
        seen += c
        assert common.lengths(model) == [seen] * len(layers), (seen, common.lengths(model))
    return np.concatenate(out, axis = 1)


@pytest.mark.parametrize('cut', list(CUTS), ids = list(CUTS))
@pytest.mark.parametrize('case', common.GPT_IDS)
@pytest.mark.parametrize('config', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac05_incremental_logits_equal_the_full_forward(config, case, cut):
    """AC-05 / FR-02: for every GPT configuration (learned, sinusoidal with rms norm, rotary, rotary with experts and tie_weights, learned
    with experts, sinusoidal with dropout and tie_weights), on both backends and in both modes, the logits of the pieces of a sequence of 8
    tokens (at once, one by one, 3 + 1 + 4, 1 + 7, 4 + 4) given after start_cache() on every layer of all_layers() that has it equal the
    logits of one full forward within 1e-10 (float64); every started layer reports the positions seen; the mode is on for the number of
    layers that the configuration has (the blocks' attention layers and the positional layer unless rotary)."""
    backend_name, mode = config
    common.setup(backend_name, mode, 'float64')
    model = common.make_gpt(case, base = BASE, seed = 12)
    x = common.tokens_np(2, T, BASE['vocab_size'], seed = 21)
    want = common.to_np(model.forward(common.tok(x), False))
    assert want.shape == (2, T, BASE['vocab_size'])
    layers = start_all(model)
    assert len(layers) == common.expected_cache_layers(case, BASE), [l.name for l in layers]
    got = run_pieces(model, x, CUTS[cut], layers)
    common.assert_close(got, want, ATOL, 'logits')
    for l in layers:
        l.stop_cache()
    assert common.all_off(model)
    common.assert_close(model.forward(common.tok(x), False), want, 1e-12, 'the full pass after stop_cache')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac05_the_layers_found_through_all_layers_include_the_nested_attention(backend_name):
    """AC-05: the attention layers that start_cache reaches are the 'attention' sublayers of the blocks (named
    transformerblock_<n>/attention), found through all_layers(); a TransformerBlock itself has no start_cache."""
    common.setup(backend_name, 'manual', 'float64')
    model = common.make_gpt('learned', base = BASE)
    names = sorted(l.name for l in common.cache_layers(model))
    assert names == ['positionalembedding_1', 'transformerblock_1/attention', 'transformerblock_2/attention'], names
    assert not [l for l in model.all_layers() if type(l).__name__ == 'TransformerBlock' and hasattr(l, 'start_cache')]


@pytest.mark.parametrize('config', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac05_a_longer_run_with_a_restart_in_the_middle(config):
    """AC-05 / section 8: after a first run the layers are stopped and started again; the second sequence (other tokens, other batch size 3)
    gives the logits of its own full forward, so no key, value or position count of the first run is left."""
    backend_name, mode = config
    common.setup(backend_name, mode, 'float64')
    model = common.make_gpt('rotary_experts_tied', base = BASE, seed = 4)
    first, second = common.tokens_np(2, 5, BASE['vocab_size'], 1), common.tokens_np(3, T, BASE['vocab_size'], 2)
    want = common.to_np(model.forward(common.tok(second), False))
    layers = start_all(model)
    assert len(layers) == common.expected_cache_layers('rotary_experts_tied', BASE)
    run_pieces(model, first, [2, 3], layers)
    for l in layers:
        l.stop_cache()
    layers = start_all(model)
    common.assert_close(run_pieces(model, second, [1, 5, 2], layers), want, ATOL, 'logits')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('case', ['learned', 'rotary'])
def test_ac05_float32_logits_agree_within_1e_4(backend_name, case):
    """AC-05 / section 3: in float32 the incremental logits equal the full forward within 1e-4 (cut 3 + 1 + 4), and the logits are
    float32."""
    common.setup(backend_name, 'manual', 'float32')
    model = common.make_gpt(case, base = BASE, seed = 12)
    x = common.tokens_np(2, T, BASE['vocab_size'], seed = 21)
    want = common.to_np(model.forward(common.tok(x), False))
    layers = start_all(model)
    assert len(layers) == common.expected_cache_layers(case, BASE)
    got = run_pieces(model, x, [3, 1, 4], layers)
    assert got.dtype == np.float32
    common.assert_close(got, want, 1e-4, 'logits')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac05_a_model_with_a_learned_table_raises_beyond_max_length_and_keeps_its_state(backend_name):
    """AC-05 / section 9: with learned positions the model raises ValueError when the positions seen would pass max_length (8 + 1), every
    layer keeps its count, and after stop_cache the model's full forward is as before."""
    common.setup(backend_name, 'manual', 'float64')
    model = common.make_gpt('learned', base = BASE, seed = 12)
    x = common.tokens_np(2, T + 1, BASE['vocab_size'], seed = 21)
    want = common.to_np(model.forward(common.tok(x[:, :T]), False))
    layers = start_all(model)
    assert len(layers) == common.expected_cache_layers('learned', BASE)
    run_pieces(model, x, [5, 3], layers)
    with pytest.raises(ValueError):
        model.forward(common.tok(x[:, T:]), False)
    assert common.lengths(model) == [T] * len(layers), 'a failed piece must leave every count as it was'
    for l in layers:
        l.stop_cache()
    common.assert_close(model.forward(common.tok(x[:, :T]), False), want, 1e-12, 'logits')
