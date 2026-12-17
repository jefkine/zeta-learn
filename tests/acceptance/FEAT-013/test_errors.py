# -*- coding: utf-8 -*-
"""FEAT-013 AC-09: every error of spec section 9, with the stated exception, the stated content and the stated state.
  - generate(..., use_cache = x) with x not a bool: ValueError naming use_cache, before anything else is done (no forward call, no draw of the
    backend generator, no layer in the mode);
  - backward of MultiHeadAttention, PositionalEmbedding or PositionalEncoding while the mode is on: RuntimeError whose message names the cache;
  - MultiHeadAttention.forward in the mode with another batch size than the cached one: ValueError giving both sizes, the cache unchanged;
  - PositionalEmbedding.forward in the mode beyond max_length: the existing ValueError, cached_length unchanged (also in test_positions.py)."""

import re

import numpy as np
import pytest

import f13common as common

V  = common.GEN['vocab_size']
ML = common.GEN['max_length']


def has_number(message, n):
    return re.search(r'(?<![0-9.])' + str(n) + r'(?![0-9])', message) is not None


# ------------------------------------------------------------------ use_cache is not a bool

NOT_BOOL = [1, 0, None, 'yes', 'True', 1.0, [True], (False,), 2]
NOT_BOOL_IDS = ['1', '0', 'None', 'yes', 'True-str', '1.0', 'list', 'tuple', '2']


@pytest.mark.parametrize('value', NOT_BOOL, ids = NOT_BOOL_IDS)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac09_use_cache_that_is_not_a_bool_is_a_value_error_naming_it(backend_name, value):
    """AC-09 / section 9: generate(prompt, 4, use_cache = x) with x an int (1, 0, 2), None, a string, a float, a list or a tuple raises
    ValueError whose message names use_cache."""
    common.setup(backend_name, 'manual', 'float64')
    model = common.make_gpt('learned', seed = 5)
    with pytest.raises(ValueError, match = 'use_cache'):
        model.generate([1, 2, 3], 4, temperature = 0, use_cache = value)


@pytest.mark.parametrize('temperature', [0, 1.0])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac09_the_check_comes_before_anything_else_is_done(backend_name, temperature):
    """AC-09 / section 9: with use_cache = 1 generate raises before it feeds the model (forward is not called), before it draws (the next
    draws of the backend generator are those of a generator seeded the same and not used) and before it starts the mode (no layer has
    cached_length other than None), also with a valid prompt, max_new_tokens 5 and temperature 0 or 1.0."""
    B = common.setup(backend_name, 'manual', 'float64')
    model = common.make_gpt('rotary', seed = 5)
    calls = common.spy_forward(model)
    B.seed(99)
    with pytest.raises(ValueError, match = 'use_cache'):
        model.generate([[1, 2, 3], [3, 2, 1]], 5, temperature = temperature, use_cache = 1)
    after = common.count_draws(B)
    common.restore(model)
    assert calls == []
    B.seed(99)
    assert after == common.count_draws(B)
    assert common.all_off(model)


@pytest.mark.parametrize('value', [True, False])
def test_ac09_a_bool_is_accepted(value):
    """AC-09 (control): use_cache = True and False are accepted and give an array of the right shape."""
    common.setup('numpy', 'manual', 'float64')
    model = common.make_gpt('learned', seed = 5)
    assert model.generate([1, 2, 3], 4, temperature = 0, use_cache = value).shape == (7,)


# ------------------------------------------------------------------ backward in the mode

def layer_of(name):
    if name == 'MultiHeadAttention':
        return common.make_mha(2, 8, causal = True, rotary = True)
    return common.make_pos('learned' if name == 'PositionalEmbedding' else 'sinusoidal', 8, 6)


LAYERS = ['MultiHeadAttention', 'PositionalEmbedding', 'PositionalEncoding']


@pytest.mark.parametrize('name', LAYERS)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac09_backward_while_the_mode_is_on_raises_runtime_error_naming_the_cache(backend_name, name):
    """AC-09 / section 9: backward of each of the three layers after a forward in the mode raises RuntimeError whose message contains the
    word cache (any case); cached_length is unchanged by the failed call."""
    common.setup(backend_name, 'manual', 'float64')
    layer = layer_of(name)
    x = common.arr(common.formula_input((2, 4, 8), 0.3))
    layer.start_cache()
    layer.forward(x[:, :3], True)
    with pytest.raises(RuntimeError) as err:
        layer.backward(common.arr(common.formula_input((2, 3, 8), 0.9)))
    assert 'cache' in str(err.value).lower(), str(err.value)
    assert layer.cached_length == 3


@pytest.mark.parametrize('name', LAYERS)
def test_ac09_backward_with_the_mode_on_before_any_forward_also_raises(name):
    """AC-09 / section 9: backward right after start_cache() (no forward yet) raises RuntimeError naming the cache."""
    common.setup('numpy', 'manual', 'float64')
    layer = layer_of(name)
    layer.start_cache()
    with pytest.raises(RuntimeError) as err:
        layer.backward(common.arr(common.formula_input((2, 3, 8), 0.9)))
    assert 'cache' in str(err.value).lower()


@pytest.mark.parametrize('name', LAYERS)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac09_backward_works_again_after_stop_cache(backend_name, name):
    """AC-09 (control) / section 4: after stop_cache() a forward and backward over the whole input work and the gradient for the input
    has the shape of the input (the mode is for inference only while it is on)."""
    common.setup(backend_name, 'manual', 'float64')
    layer = layer_of(name)
    x = common.arr(common.formula_input((2, 4, 8), 0.3))
    layer.start_cache()
    layer.forward(x, True)
    layer.stop_cache()
    layer.forward(x, True)
    dx = layer.backward(common.arr(common.formula_input((2, 4, 8), 0.9)))
    assert tuple(common.to_np(dx).shape) == (2, 4, 8)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac09_the_model_backward_through_a_layer_in_the_mode_raises(backend_name):
    """AC-09: a GPT whose layers are started and fed in training mode raises RuntimeError (naming the cache) on the model's backward,
    which reaches the output layer first and then the layers in the mode."""
    common.setup(backend_name, 'manual', 'float64')
    model = common.make_gpt('learned', seed = 5)
    for l in common.cache_layers(model):
        l.start_cache()
    out = model.forward(common.tok(common.tokens_np(2, 3, V)), True)
    with pytest.raises(RuntimeError) as err:
        model.backward(common.arr(np.ones(tuple(common.to_np(out).shape))))
    assert 'cache' in str(err.value).lower()


# ------------------------------------------------------------------ batch size

@pytest.mark.parametrize('rotary', [False, True], ids = ['plain', 'rotary'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac09_another_batch_size_is_a_value_error_giving_both_sizes_and_the_cache_is_unchanged(backend_name, rotary):
    """AC-09 / section 9: after a piece with batch size 3, a piece with batch size 5 raises ValueError whose message gives both sizes (3
    and 5 as numbers), cached_length stays 2, and the next piece with batch size 3 gives the rows of the full pass (the cache holds
    only what the first piece put there); the same holds for a piece of batch size 1."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.make_mha(2, 8, causal = True, rotary = rotary, seed = 3)
    x = common.formula_input((3, 5, 8), 0.7)
    want = common.to_np(layer.forward(common.arr(x), False))
    layer.start_cache()
    layer.forward(common.arr(x[:, :2]), False)
    for bad in (5, 1):
        other = common.arr(common.formula_input((bad, 1, 8), 1.1))
        with pytest.raises(ValueError) as err:
            layer.forward(other, False)
        message = str(err.value)
        assert has_number(message, 3) and has_number(message, bad), message
        assert layer.cached_length == 2
    common.assert_close(layer.forward(common.arr(x[:, 2:]), False), want[:, 2:], 1e-10, 'rows after the failed pieces')
    assert layer.cached_length == 5


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac09_the_first_piece_after_start_cache_sets_the_batch_size(backend_name):
    """AC-09 / section 4: the batch size is the one of the first piece after start_cache(), whatever it is (here 1, then 4 raises)."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.make_mha(2, 8, causal = True, rotary = True)
    layer.start_cache()
    layer.forward(common.arr(common.formula_input((1, 2, 8), 0.1)), False)
    with pytest.raises(ValueError):
        layer.forward(common.arr(common.formula_input((4, 1, 8), 0.2)), False)
    assert layer.cached_length == 2


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac09_the_model_reports_a_changed_batch_size_through_the_attention_layer(backend_name):
    """AC-09: feeding a model with started layers a piece of 2 rows and then a piece of 3 rows raises ValueError (from the attention layer
    or an earlier layer); afterwards stop_cache on every layer gives a model that forwards as before."""
    common.setup(backend_name, 'manual', 'float64')
    model = common.make_gpt('rotary', seed = 5)
    want = common.to_np(model.forward(common.tok(common.tokens_np(2, 4, V, 3)), False))
    layers = common.cache_layers(model)
    for l in layers:
        l.start_cache()
    model.forward(common.tok(common.tokens_np(2, 2, V, 3)), False)
    with pytest.raises(ValueError):
        model.forward(common.tok(common.tokens_np(3, 1, V, 4)), False)
    for l in layers:
        l.stop_cache()
    common.assert_close(model.forward(common.tok(common.tokens_np(2, 4, V, 3)), False), want, 1e-12, 'logits')
