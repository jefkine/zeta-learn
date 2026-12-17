# -*- coding: utf-8 -*-
"""FEAT-013 AC-01: the interface. MultiHeadAttention, PositionalEmbedding and PositionalEncoding have start_cache(), stop_cache() and the
attribute cached_length (None when off, the number of positions seen since start_cache() when on, updated by each forward); no other layer
class exported from ztlearn.dl.layers has them; generate has the argument use_cache after top_k with the default False. Names of the private
attributes that hold the cache are the implementer's and are not looked at."""

import inspect
import numbers

import numpy as np
import pytest

import f13common as common

LAYER_NAMES = ['MultiHeadAttention', 'PositionalEmbedding', 'PositionalEncoding']


def layer_classes():
    from ztlearn.dl import layers
    return {n: c for n, c in inspect.getmembers(layers, inspect.isclass)}


def make(name, **kwargs):
    if name == 'MultiHeadAttention':
        return common.make_mha(2, 8, causal = True, **kwargs)
    return common.make_pos('learned' if name == 'PositionalEmbedding' else 'sinusoidal', 8)


def x_of(t, n = 2, dim = 8):
    return common.arr(common.formula_input((n, t, dim), 0.3))


def is_count(value, expected):
    return isinstance(value, numbers.Integral) and not isinstance(value, bool) and int(value) == expected


@pytest.mark.parametrize('name', LAYER_NAMES)
def test_ac01_the_three_layers_have_the_methods_and_the_attribute(name):
    """AC-01: MultiHeadAttention, PositionalEmbedding and PositionalEncoding have callable start_cache and stop_cache and the attribute
    cached_length, on the class and on a built instance."""
    common.setup('numpy', 'manual', 'float64')
    cls = layer_classes()[name]
    for method in ('start_cache', 'stop_cache'):
        assert callable(getattr(cls, method, None)), '{}.{} is missing'.format(name, method)
    assert hasattr(cls, 'cached_length'), name + '.cached_length is missing'
    layer = make(name)
    assert callable(layer.start_cache) and callable(layer.stop_cache) and hasattr(layer, 'cached_length')


@pytest.mark.parametrize('name', LAYER_NAMES)
def test_ac01_no_other_layer_class_has_the_interface(name):
    """AC-01: among the classes exported from ztlearn.dl.layers exactly the three named layers have any of start_cache, stop_cache and
    cached_length (the single-head Attention, TransformerBlock, Dense, the norms and the other layers do not)."""
    classes = layer_classes()
    assert classes[name] is not None
    having  = sorted(n for n, c in classes.items() if any(hasattr(c, m) for m in common.METHODS))
    assert having == sorted(LAYER_NAMES), having


@pytest.mark.parametrize('name', LAYER_NAMES)
def test_ac01_cached_length_is_none_when_off_and_counts_the_positions_seen(name):
    """AC-01 / section 4: cached_length is None on a built layer; start_cache() makes it 0; each forward with t positions adds t (here 3,
    then 1, then 2: 3, 4, 6); stop_cache() makes it None; the passes use pieces of one input."""
    common.setup('numpy', 'manual', 'float64')
    layer = make(name)
    assert layer.cached_length is None
    layer.start_cache()
    assert is_count(layer.cached_length, 0), layer.cached_length
    x, seen = x_of(6), 0
    for piece in (3, 1, 2):
        layer.forward(x[:, seen:seen + piece], False)
        seen += piece
        assert is_count(layer.cached_length, seen), (piece, layer.cached_length)
    layer.stop_cache()
    assert layer.cached_length is None


@pytest.mark.parametrize('name', LAYER_NAMES)
def test_ac01_a_forward_with_the_mode_off_leaves_cached_length_none(name):
    """AC-01 / FR-05: without start_cache() forward leaves cached_length None, whatever the length of the input."""
    common.setup('numpy', 'manual', 'float64')
    layer = make(name)
    for t in (1, 4, 6):
        layer.forward(x_of(t), False)
        assert layer.cached_length is None


@pytest.mark.parametrize('name', LAYER_NAMES)
def test_ac01_start_twice_drops_what_was_cached_and_stop_twice_or_without_start_is_harmless(name):
    """AC-01 / section 8: start_cache() a second time sets cached_length back to 0; stop_cache() twice, and stop_cache() on a layer that
    never started, do nothing (cached_length stays None, no error)."""
    common.setup('numpy', 'manual', 'float64')
    layer = make(name)
    layer.stop_cache()
    assert layer.cached_length is None
    layer.start_cache()
    layer.forward(x_of(3), False)
    assert is_count(layer.cached_length, 3)
    layer.start_cache()
    assert is_count(layer.cached_length, 0)
    layer.forward(x_of(2), False)
    assert is_count(layer.cached_length, 2)
    layer.stop_cache()
    layer.stop_cache()
    assert layer.cached_length is None


@pytest.mark.parametrize('name', LAYER_NAMES)
def test_ac01_building_the_layer_again_turns_the_mode_off(name):
    """AC-01 / section 4: build() on a layer whose mode is on turns it off (cached_length None)."""
    common.setup('numpy', 'manual', 'float64')
    layer = make(name)
    layer.start_cache()
    layer.forward(x_of(2), False)
    layer.build((6, 8))
    assert layer.cached_length is None


@pytest.mark.parametrize('name', LAYER_NAMES)
def test_ac01_two_layers_do_not_share_the_count(name):
    """AC-01: the position count belongs to the layer: two layers of one class have their own cached_length."""
    common.setup('numpy', 'manual', 'float64')
    a, b = make(name), make(name)
    a.start_cache()
    a.forward(x_of(3), False)
    assert b.cached_length is None and is_count(a.cached_length, 3)
    b.start_cache()
    assert is_count(a.cached_length, 3) and is_count(b.cached_length, 0)


def test_ac01_generate_has_use_cache_after_top_k_with_the_default_false():
    """AC-01 / FR-03: the first five names of generate are tokens, max_new_tokens, temperature, top_k, use_cache; the earlier defaults are
    those of before (temperature 1.0, top_k None, tokens and max_new_tokens without default) and use_cache defaults to False. Arguments
    that a later task adds after use_cache are tolerated."""
    common.setup('numpy', 'manual', 'float64')
    sig   = inspect.signature(common.make_gpt('learned').generate)
    names = list(sig.parameters)
    assert names[:5] == ['tokens', 'max_new_tokens', 'temperature', 'top_k', 'use_cache'], names
    p = sig.parameters
    assert p['tokens'].default is inspect.Parameter.empty and p['max_new_tokens'].default is inspect.Parameter.empty
    assert p['temperature'].default == 1.0 and p['top_k'].default is None
    assert p['use_cache'].default is False
    assert all(q.kind is not inspect.Parameter.KEYWORD_ONLY for q in list(p.values())[:5])


def test_ac01_use_cache_can_be_given_by_position_as_the_fifth_argument():
    """AC-01 / FR-03: generate(prompt, n, temperature, top_k, use_cache) with the fifth argument by position gives the same tokens as the
    keyword; the result is a numpy int64 array as before."""
    common.setup('numpy', 'manual', 'float64')
    model = common.make_gpt('learned')
    by_keyword  = model.generate([1, 2, 3], 4, temperature = 0, use_cache = True)
    by_position = model.generate([1, 2, 3], 4, 0, None, True)
    assert type(by_position) is np.ndarray and by_position.dtype == np.int64 and by_position.shape == (7,)
    assert np.array_equal(by_keyword, by_position)
    assert np.array_equal(by_position, model.generate([1, 2, 3], 4, 0, None, False))
