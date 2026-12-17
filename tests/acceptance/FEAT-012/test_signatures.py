# -*- coding: utf-8 -*-
"""FEAT-012 AC-01: signatures. rotary is the argument after causal of MultiHeadAttention and after feed_forward of TransformerBlock, default
False; the attributes hold the value; the block's attention sublayer has the block's rotary; sublayers, parameter names and shapes are the
same for both values. Arguments that a later task adds after rotary are tolerated."""

import inspect

import pytest

import f12common as common

EMPTY = inspect.Parameter.empty


def test_ac01_multi_head_attention_signature_has_rotary_after_causal_with_default_false():
    """AC-01: the first two parameters of MultiHeadAttention are num_heads (no default) and causal (False), the next is rotary with the
    default False (a bool); arguments added after rotary by later tasks are tolerated."""
    from ztlearn.dl.layers import MultiHeadAttention
    params = inspect.signature(MultiHeadAttention).parameters
    names  = list(params)
    assert names[:3] == ['num_heads', 'causal', 'rotary'], names
    assert params['num_heads'].default is EMPTY and params['causal'].default is False and params['rotary'].default is False


def test_ac01_transformer_block_signature_has_rotary_after_feed_forward_with_default_false():
    """AC-01: the first seven parameters of TransformerBlock and their defaults are those of ae180a0 (num_heads, units None, activation
    'gelu', dropout 0.0, causal False, normalization 'layer', feed_forward None); the next is rotary with the default False; later
    arguments are tolerated."""
    from ztlearn.dl.layers import TransformerBlock
    params = inspect.signature(TransformerBlock).parameters
    names  = list(params)
    assert names[:8] == common.BLOCK_ARGS + ['rotary'], names
    want = [EMPTY, None, 'gelu', 0.0, False, 'layer', None]
    assert [params[n].default for n in names[:7]] == want
    assert params['rotary'].default is False and type(params['dropout'].default) is float


def test_ac01_the_single_head_attention_layer_does_not_get_rotary():
    """AC-01 / spec section 2 (out of scope): Attention(units = None, causal = False) keeps exactly these parameters."""
    from ztlearn.dl.layers import Attention
    assert list(inspect.signature(Attention).parameters) == ['units', 'causal']


@pytest.mark.parametrize('value', [False, True])
def test_ac01_the_multi_head_attention_attribute_holds_the_value(value):
    """AC-01: MultiHeadAttention(2, rotary = value).rotary is value; without the argument it is False; the other attributes are as before."""
    from ztlearn.dl.layers import MultiHeadAttention
    layer = MultiHeadAttention(2, causal = True, rotary = value)
    assert layer.rotary is value and layer.causal is True and layer.num_heads == 2
    assert MultiHeadAttention(2).rotary is False
    assert MultiHeadAttention(2, True, value).rotary is value       # positional use: causal, then rotary


@pytest.mark.parametrize('value', [False, True])
def test_ac01_the_block_attribute_holds_the_value_and_the_attention_sublayer_has_it(value):
    """AC-01 / FR-03: TransformerBlock(2, rotary = value).rotary is value (False without the argument); after build the attention sublayer
    is a MultiHeadAttention with rotary value, causal as given by the block."""
    from ztlearn.dl.layers import TransformerBlock, MultiHeadAttention
    common.setup('numpy', 'manual', 'float32')
    assert TransformerBlock(2).rotary is False
    for causal in (False, True):
        block = common.make_block(2, 8, 6, causal = causal, rotary = value)
        assert block.rotary is value
        att = common.attention_of(block)
        assert type(att) is MultiHeadAttention and att.rotary is value and att.causal is causal
    assert common.attention_of(common.make_block(2, 8, 6)).rotary is False


@pytest.mark.parametrize('kind', ['mha', 'block'])
@pytest.mark.parametrize('causal', [False, True])
def test_ac01_sublayers_parameter_names_and_shapes_are_the_same_for_both_values(kind, causal):
    """AC-01 / FR-01: the layer built with rotary = True has the same sublayer names (and classes), the same parameter names in the same
    order and the same shapes as with rotary = False and as without the argument; no parameter is added; output_shape is the same."""
    common.setup('numpy', 'manual', 'float32')
    make = common.make_mha if kind == 'mha' else common.make_block
    layers = [make(2, 8, 6, causal = causal, rotary = r) for r in (None, False, True)]

    def description(layer):
        return ([(s.name, type(s).__name__) for s in layer.sublayers()], [(p.name, tuple(p.value.shape)) for p in layer.parameters()],
                tuple(layer.output_shape))

    base = description(layers[0])
    assert description(layers[1]) == base and description(layers[2]) == base
    assert len(layers[2].parameters()) == len(layers[0].parameters())
    if kind == 'mha':
        assert [p.name for p in layers[2].parameters()] == ['att/{}/{}'.format(q, w) for q in ('query', 'key', 'value', 'output')
                                                           for w in ('weights', 'bias')]


def test_ac01_a_new_attribute_holds_no_parameter_of_its_own():
    """AC-01 / FR-01: a rotary MultiHeadAttention has exactly 8 parameters (four Dense sublayers) and a rotary TransformerBlock has the same
    number of parameters as the one without."""
    common.setup('numpy', 'manual', 'float32')
    assert len(common.make_mha(4, 8, 6, rotary = True).parameters()) == 8
    assert len(common.make_block(2, 8, 6, rotary = True).parameters()) == len(common.make_block(2, 8, 6, rotary = False).parameters())


def test_ac01_the_layers_packages_export_no_new_name():
    """AC-01 / spec section 4: no class or function is added for the rotation to ztlearn.dl.layers (no name containing rotary, rope or
    rotation is exported there)."""
    from ztlearn.dl import layers
    names = [n for n in dir(layers) if not n.startswith('_')]
    assert not [n for n in names if any(w in n.lower() for w in ('rotary', 'rope', 'rotation', 'rotate'))], names
