# -*- coding: utf-8 -*-
"""FEAT-016 AC-02: the unmasked path. With no mask, no pad token and no end token, the outputs, attention weights, input and parameter gradients of
MultiHeadAttention (causal, rotary), TransformerBlock, CrossAttention and DecoderBlock, and the logits, loss, gradients and greedy / sampled translate tokens
(and the next draw) of a Transformer, equal the values stored from 6b19be5 (gen_stored.py; numpy, float64, manual) bit for bit; an all-ones mask or
context_mask equals no mask (AC-03 / AC-04 check that for the layers, here for a model with a pad token and a source without padding); auto mode gives the
stored gradients within 1e-10."""

import numpy as np
import pytest

import f16common as common

STORED = common.stored('unmasked_6b19be5.json')


def test_ac02_the_stored_data_is_that_of_6b19be5():
    """AC-02 (data): five layer cases and two model cases, each with finite values and one gradient per parameter."""
    assert sorted(STORED) == ['block', 'cross', 'decoder', 'mha_causal', 'mha_rotary', 'model_learned', 'model_sinusoidal']
    for rec in STORED.values():
        assert rec['grads'] and all(np.all(np.isfinite(np.array(g))) for g in rec['grads'].values())


def test_ac02_layers_and_models_called_as_before_give_the_stored_values_bit_for_bit():
    """AC-02: every stored output, weight, gradient, token and draw is reproduced exactly (JSON floats round-trip)."""
    got = common.unmasked_scenario('numpy')
    assert sorted(got) == sorted(STORED)
    for name, rec in STORED.items():
        assert got[name] == rec, name


@pytest.mark.parametrize('name', ['model_learned', 'model_sinusoidal'])
def test_ac02_auto_mode_gives_the_stored_model_gradients(name):
    """AC-02: in auto mode the loss and gradients of the model without a pad token equal the manual values stored from 6b19be5 within 1e-10."""
    from ztlearn.dl.models import Transformer
    from ztlearn.optimizers import register_opt
    common.setup('numpy', 'auto', 'float64')
    sizes = dict(source_vocab = 6, target_vocab = 7, source_length = 4, target_length = 3, embedding_dim = 8, num_layers = 2, num_heads = 2, positional = name.split('_')[1])
    model = Transformer(**sizes)
    common.seed_random(model)
    model.compile(optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
    rng = np.random.RandomState(2)
    x   = np.concatenate([rng.randint(0, 6, (3, 4)), rng.randint(0, 7, (3, 3))], axis = 1)
    loss, grads = common.int_grads(model, x, rng.randint(0, 7, (3, 3)))
    assert abs(loss - STORED[name]['loss']) <= 1e-10
    for key, want in STORED[name]['grads'].items():
        common.assert_close(grads[key], np.array(want), 1e-10, key)


def test_ac02_a_model_with_a_pad_token_and_a_source_without_padding_equals_the_unmasked_model():
    """AC-02 / section 8: 'a source with no padding in a model with pad_token: identical to the unmasked result': the logits of Transformer(pad_token = 0)
    on sources with no pad token equal those of the same weights with pad_token = None, bit for bit; so do the greedy tokens of translate."""
    common.setup('numpy', 'manual', 'float64')
    plain  = common.make_model(compile_it = False)
    padded = common.make_model(compile_it = False, pad_token = common.PAD)
    assert [p.name for p in plain.parameters()] == [p.name for p in padded.parameters()]
    src = np.array([[3, 1, 4, 2, 5], [2, 5, 1, 3, 4]])
    x   = np.concatenate([src, np.array([[1, 2, 3, 4], [1, 5, 6, 2]])], axis = 1)
    assert np.array_equal(common.to_np(plain.forward(common.arr(x), False)), common.to_np(padded.forward(common.arr(x), False)))
    assert np.array_equal(plain.translate(src, 1), padded.translate(src, 1))
