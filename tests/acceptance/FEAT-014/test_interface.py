# -*- coding: utf-8 -*-
"""FEAT-014 AC-01: interface and structure (spec sections 4 and 5). Exports, constructor arguments (the leading names and defaults the spec
gives; arguments a later task adds after them are tolerated), sublayer names, order and types, no own parameter, parameter names, input_shape
and output_shape, the attention weights None before the first pass. The names of private attributes are the implementer's and are not looked at."""

import inspect

import numpy as np
import pytest

import f14common as common

EMPTY = inspect.Parameter.empty
BLOCK_ARGS     = ['num_heads', 'units', 'activation', 'dropout', 'causal', 'normalization']
BLOCK_DEFAULTS = [EMPTY, None, 'gelu', 0.0, True, 'layer']


def test_ac01_the_classes_are_exported_from_their_packages_and_from_layers():
    """AC-01 / section 4 (Exports): CrossAttention is importable from ztlearn.dl.layers.attention and ztlearn.dl.layers (the same class),
    DecoderBlock from ztlearn.dl.layers.transformer and ztlearn.dl.layers (the same class); both are Layer subclasses defined in
    attention/cross.py and transformer/decoder.py."""
    from ztlearn.dl import layers
    from ztlearn.dl.layers import attention, transformer
    assert layers.CrossAttention is attention.CrossAttention and layers.DecoderBlock is transformer.DecoderBlock
    for cls, module in ((layers.CrossAttention, 'ztlearn.dl.layers.attention.cross'), (layers.DecoderBlock, 'ztlearn.dl.layers.transformer.decoder')):
        assert inspect.isclass(cls) and issubclass(cls, layers.Layer) and cls is not layers.Layer
        assert cls.__module__ == module, cls.__module__


def test_ac01_cross_attention_constructor_takes_num_heads_without_default():
    """AC-01: the first parameter of CrossAttention is num_heads, with no default; arguments added after it by later tasks are tolerated."""
    from ztlearn.dl.layers import CrossAttention
    params = inspect.signature(CrossAttention).parameters
    assert list(params)[:1] == ['num_heads'], list(params)
    assert params['num_heads'].default is EMPTY
    assert CrossAttention(3).num_heads == 3


def test_ac01_decoder_block_constructor_has_the_arguments_and_defaults_of_section_4():
    """AC-01: the first six parameters of DecoderBlock are num_heads (no default), units (None), activation ('gelu'), dropout (0.0, a float),
    causal (True, so the default differs from TransformerBlock) and normalization ('layer'); later arguments are tolerated; no argument
    named rotary or feed_forward is required (they are out of scope)."""
    from ztlearn.dl.layers import DecoderBlock
    params = inspect.signature(DecoderBlock).parameters
    names  = list(params)
    assert names[:6] == BLOCK_ARGS, names
    assert [params[n].default for n in names[:6]] == BLOCK_DEFAULTS
    assert type(params['dropout'].default) is float and params['causal'].default is True


def test_ac01_decoder_block_attributes_hold_the_arguments():
    """AC-01: DecoderBlock(2, units = 6, activation = 'relu', dropout = 0.2, causal = False, normalization = 'rms') keeps the values as the
    attributes num_heads, units, activation, dropout, causal and normalization (the names of TransformerBlock); the defaults are those of
    the signature."""
    from ztlearn.dl.layers import DecoderBlock
    block = DecoderBlock(2, units = 6, activation = 'relu', dropout = 0.2, causal = False, normalization = 'rms')
    assert (block.num_heads, block.units, block.activation, block.dropout, block.causal, block.normalization) == (2, 6, 'relu', 0.2, False, 'rms')
    default = DecoderBlock(4)
    assert (default.num_heads, default.units, default.activation, default.dropout, default.causal, default.normalization) == \
        (4, None, 'gelu', 0.0, True, 'layer')


def test_ac01_the_new_layers_have_no_cache_interface():
    """AC-01 / section 2 (out of scope, D4): neither class has start_cache, stop_cache or cached_length (no KV cache for cross-attention)."""
    from ztlearn.dl.layers import CrossAttention, DecoderBlock
    for cls in (CrossAttention, DecoderBlock):
        for name in ('start_cache', 'stop_cache', 'cached_length'):
            assert not hasattr(cls, name), '{}.{}'.format(cls.__name__, name)


# ------------------------------------------------------------------ CrossAttention structure

def test_ac01_cross_attention_sublayers_names_order_and_types():
    """AC-01 / section 4: CrossAttention has the sublayers query, key, value, output in this order, all Dense, named <layer>/<sublayer>;
    it has no parameter of its own (every parameter belongs to a sublayer)."""
    from ztlearn.dl.layers import Dense
    common.setup('numpy', 'manual', 'float32')
    layer = common.make_cross(common.CROSS_CASES['h2_spec'], name = 'crs')
    subs  = layer.sublayers()
    assert [s.name for s in subs] == ['crs/query', 'crs/key', 'crs/value', 'crs/output']
    assert all(type(s) is Dense for s in subs)
    assert len(layer.parameters()) == sum(len(s.parameters()) for s in subs) == 8


def test_ac01_cross_attention_parameter_names_order_and_shapes():
    """AC-01 / sections 4 and 5: the eight parameters are <layer>/<sublayer>/weights and /bias in the order query, key, value, output; the
    weights are (D, D) for query and output and (C, D) for key and value (C maps to D); each bias has D entries."""
    common.setup('numpy', 'manual', 'float32')
    case  = common.CROSS_CASES['h2_spec']
    layer = common.make_cross(case, name = 'crs')
    d, c  = case['d'], case['c']
    want  = [('crs/query/weights', (d, d)), ('crs/query/bias', d), ('crs/key/weights', (c, d)), ('crs/key/bias', d),
             ('crs/value/weights', (c, d)), ('crs/value/bias', d), ('crs/output/weights', (d, d)), ('crs/output/bias', d)]
    got = [(p.name, tuple(p.value.shape) if p.name.endswith('weights') else int(np.prod(p.value.shape))) for p in layer.parameters()]
    assert got == want


@pytest.mark.parametrize('shapes', [[(5, 8), (7, 6)], ((5, 8), (7, 6))], ids = ['list', 'tuple'])
def test_ac01_cross_attention_input_and_output_shape(shapes):
    """AC-01 / section 4: build takes a pair of per-sample shapes [(T, D), (S, C)] (a list or a tuple of two); input_shape is then the tuple
    ((T, D), (S, C)) and output_shape is (T, D)."""
    from ztlearn.dl.layers import CrossAttention
    layer = CrossAttention(2)
    layer.build(shapes)
    assert layer.input_shape == ((5, 8), (7, 6))
    assert tuple(layer.output_shape) == (5, 8)


@pytest.mark.parametrize('case_id', ['h2_spec', 'h4_c_gt_d'])
def test_ac01_cross_attention_weights_are_none_before_the_first_pass_then_an_untraced_array(case_id):
    """AC-01 / section 4: attention_weights is None before the first forward pass and then an untraced array (N, h, T, S) whose rows sum to 1."""
    common.setup('numpy', 'manual', 'float32')
    case  = common.CROSS_CASES[case_id]
    layer = common.make_cross(case)
    assert layer.attention_weights is None
    x, c = common.inputs_for(case)
    layer.forward(common.pair(x, c), False)
    w = layer.attention_weights
    assert common.is_plain(w) and tuple(w.shape) == (case['n'], case['heads'], case['t'], case['s'])
    np.testing.assert_allclose(common.to_np(w).sum(axis = -1), 1.0, atol = 1e-5)


# ------------------------------------------------------------------ DecoderBlock structure

@pytest.mark.parametrize('norm, norm_class', [('layer', 'LayerNormalization'), ('rms', 'RMSNorm')])
def test_ac01_decoder_block_sublayers_names_order_and_types(norm, norm_class):
    """AC-01 / sections 4 and 5: DecoderBlock(2) built on [(5, 8), (7, 8)] has the sublayers norm_1, attention (MultiHeadAttention), norm_2,
    cross_attention (CrossAttention), norm_3, feed_forward (FeedForward), in this order, named <layer>/<sublayer>, with the norm class of
    the normalization argument, and no dropout sublayer (dropout 0)."""
    from ztlearn.dl import layers
    from ztlearn.dl.layers import DecoderBlock
    block = DecoderBlock(2, normalization = norm)
    block.name = 'dec'
    block.build([(5, 8), (7, 8)])
    assert [s.name for s in block.sublayers()] == ['dec/' + n for n in ('norm_1', 'attention', 'norm_2', 'cross_attention', 'norm_3', 'feed_forward')]
    assert [type(s) for s in block.sublayers()] == [getattr(layers, n) for n in (norm_class, 'MultiHeadAttention', norm_class, 'CrossAttention',
                                                                                 norm_class, 'FeedForward')]


def test_ac01_decoder_block_has_the_dropout_sublayers_only_when_dropout_is_positive():
    """AC-01 / section 4: with dropout > 0 the sublayers dropout_1, dropout_2 and dropout_3 (Dropout) follow feed_forward in this order
    (nine in all); with dropout 0 there are six."""
    from ztlearn.dl.layers import DecoderBlock, Dropout
    for dropout, count in ((0.0, 6), (0.25, 9)):
        block = DecoderBlock(2, dropout = dropout)
        block.name = 'dec'
        block.build([(4, 8), (5, 6)])
        names = [s.name.split('/')[-1] for s in block.sublayers()]
        assert len(names) == count, names
        if count == 9:
            assert names[6:] == ['dropout_1', 'dropout_2', 'dropout_3']
            assert all(type(s) is Dropout and s.drop == 0.25 for s in block.sublayers()[6:])


@pytest.mark.parametrize('causal', [True, False])
def test_ac01_the_attention_sublayers_follow_the_block_arguments(causal):
    """AC-01 / section 4: the attention sublayer is MultiHeadAttention(num_heads, causal = causal) (not rotary); the cross_attention sublayer is
    a CrossAttention with the same number of heads (its output is not masked: no causal argument); feed_forward has the given units and
    activation (4 * D hidden units by default)."""
    from ztlearn.dl.layers import DecoderBlock
    for units, hidden in ((None, 32), (12, 12)):
        block = DecoderBlock(4, units = units, activation = 'relu', causal = causal)
        block.build([(3, 8), (6, 5)])
        sub = {s.name.split('/')[-1]: s for s in block.sublayers()}
        assert sub['attention'].num_heads == 4 and sub['attention'].causal is causal and sub['attention'].rotary is False
        assert sub['cross_attention'].num_heads == 4
        assert sub['feed_forward'].activation == 'relu'
        hidden_params = [p for p in sub['feed_forward'].parameters() if p.name.endswith('hidden/weights')]
        assert tuple(hidden_params[0].value.shape) == (8, hidden)


def test_ac01_decoder_block_has_no_own_parameter_and_the_names_of_section_4():
    """AC-01 / FR-04: every parameter of DecoderBlock belongs to a sublayer (none of its own); the names are <layer>/<sublayer>/<parameter>,
    in the order of the sublayers (for each sublayer the parameters it lists itself); parameters() is the concatenation, no name twice."""
    from ztlearn.dl.layers import DecoderBlock
    common.setup('numpy', 'manual', 'float32')
    block = DecoderBlock(2, units = 6)
    block.name = 'dec'
    block.build([(5, 8), (7, 5)])
    subs = block.sublayers()
    assert [p.name for p in block.parameters()] == [p.name for s in subs for p in s.parameters()]
    names = [p.name for p in block.parameters()]
    assert len(names) == len(set(names))
    layer_params = ['gamma', 'beta']
    want = (['dec/norm_1/' + n for n in layer_params] +
            ['dec/attention/{}/{}'.format(q, w) for q in ('query', 'key', 'value', 'output') for w in ('weights', 'bias')] +
            ['dec/norm_2/' + n for n in layer_params] +
            ['dec/cross_attention/{}/{}'.format(q, w) for q in ('query', 'key', 'value', 'output') for w in ('weights', 'bias')] +
            ['dec/norm_3/' + n for n in layer_params] +
            ['dec/feed_forward/{}/{}'.format(q, w) for q in ('hidden', 'output') for w in ('weights', 'bias')])
    assert names == want


def test_ac01_decoder_block_rms_parameters_have_no_beta():
    """AC-01: with normalization 'rms' the three norms have a gain only (dec/norm_i/gamma)."""
    from ztlearn.dl.layers import DecoderBlock
    block = DecoderBlock(2, normalization = 'rms')
    block.name = 'dec'
    block.build([(5, 8), (7, 8)])
    names = [p.name for p in block.parameters()]
    assert [n for n in names if '/norm_' in n] == ['dec/norm_1/gamma', 'dec/norm_2/gamma', 'dec/norm_3/gamma']


@pytest.mark.parametrize('shapes, expected', [([(5, 8), (7, 8)], ((5, 8), (7, 8))), (((4, 8), (3, 5)), ((4, 8), (3, 5)))])
def test_ac01_decoder_block_input_and_output_shape(shapes, expected):
    """AC-01 / section 4: DecoderBlock built on a pair of shapes has input_shape ((T, D), (S, C)) and output_shape (T, D); C may differ from D."""
    from ztlearn.dl.layers import DecoderBlock
    block = DecoderBlock(2)
    block.build(shapes)
    assert block.input_shape == expected and tuple(block.output_shape) == expected[0]


def test_ac01_decoder_block_weights_are_none_before_the_first_pass_and_untraced_after():
    """AC-01 / section 4: attention_weights and cross_attention_weights are None before the first forward pass; afterwards the first is the
    (N, h, T, T) weights of the attention sublayer (the same values) and the second the (N, h, T, S) weights of the cross_attention sublayer."""
    common.setup('numpy', 'manual', 'float32')
    case  = common.BLOCK_CASES['layer_causal']
    block = common.make_decoder(case)
    assert block.attention_weights is None and block.cross_attention_weights is None
    x, c = common.inputs_for(case)
    block.forward(common.pair(x, c), False)
    sub = {s.name.split('/')[-1]: s for s in block.sublayers()}
    assert common.is_plain(block.attention_weights) and common.is_plain(block.cross_attention_weights)
    assert tuple(block.attention_weights.shape) == (case['n'], case['heads'], case['t'], case['t'])
    assert tuple(block.cross_attention_weights.shape) == (case['n'], case['heads'], case['t'], case['s'])
    np.testing.assert_array_equal(common.to_np(block.attention_weights), common.to_np(sub['attention'].attention_weights))
    np.testing.assert_array_equal(common.to_np(block.cross_attention_weights), common.to_np(sub['cross_attention'].attention_weights))


def test_ac01_the_layers_are_ordinary_composites_in_the_layer_tree():
    """AC-01 / FR-04: iter_layers() of a DecoderBlock lists the block first and then its descendants depth first (the nested Dense, the
    CrossAttention's own Dense sublayers included): the cross_attention sublayer's four Dense layers are named dec/cross_attention/<name>."""
    from ztlearn.dl.layers import DecoderBlock
    block = DecoderBlock(2)
    block.name = 'dec'
    block.build([(5, 8), (7, 6)])
    names = [l.name for l in block.iter_layers()]
    assert names[0] == 'dec' and len(names) == len(set(names))
    assert [n for n in names if n.startswith('dec/cross_attention/')] == ['dec/cross_attention/' + q for q in ('query', 'key', 'value', 'output')]
