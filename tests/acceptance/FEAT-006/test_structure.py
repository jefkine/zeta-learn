# -*- coding: utf-8 -*-
"""FEAT-006 AC-01: structure of FeedForward, TransformerBlock, PositionalEmbedding and PositionalEncoding: exports, constructor
signatures, sublayers and parameter names, shapes, dtype, output_shape (section 5), the model's init_method, no parameter held by the
composites, every error of sections 4 and 9 raised where the spec says."""

import importlib
import inspect

import numpy as np
import pytest

import f6common as common

BLOCK_PARTS = ['norm_1/gamma', 'norm_1/beta', 'attention/query/weights', 'attention/query/bias', 'attention/key/weights',
               'attention/key/bias', 'attention/value/weights', 'attention/value/bias', 'attention/output/weights',
               'attention/output/bias', 'norm_2/gamma', 'norm_2/beta', 'feed_forward/hidden/weights', 'feed_forward/hidden/bias',
               'feed_forward/output/weights', 'feed_forward/output/bias']
RMS_PARTS = [p for p in BLOCK_PARTS if p not in ('norm_1/beta', 'norm_2/beta')]


def build(kind, shape = (6, 8), name = 'lyr', dtype = 'float32', **kwargs):
    common.setup('numpy', 'manual', dtype)
    layer = common.construct(kind, **kwargs)
    if name:
        layer.name = name
    layer.build(shape)
    return layer


# ------------------------------------------------------------------ exports and signatures

@pytest.mark.parametrize('name', common.NEW_CLASSES)
def test_ac01_the_class_is_an_exported_layer_subclass_in_the_new_package(name):
    """AC-01 / FR-08: ztlearn.dl.layers exports the class, a Layer subclass that lives in ztlearn.dl.layers.transformer (the package is importable and exports it too) and defines its own backward (FR-05)."""
    from ztlearn.dl import layers
    cls = getattr(layers, name)
    assert inspect.isclass(cls) and issubclass(cls, layers.Layer) and cls is not layers.Layer
    assert cls.__module__.startswith('ztlearn.dl.layers.transformer')
    assert getattr(importlib.import_module('ztlearn.dl.layers.transformer'), name) is cls
    assert 'backward' in cls.__dict__


def test_ac01_constructor_signatures_and_defaults():
    """AC-01: FeedForward(units = None, activation = 'gelu'); TransformerBlock(num_heads, units = None, activation = 'gelu', dropout = 0.0, causal = False, normalization = 'layer', feed_forward = None) (the last argument added by FEAT-009; its first seven names and defaults are compared, so arguments added after feed_forward are tolerated, as FEAT-012 adds rotary); PositionalEmbedding(max_length = None); PositionalEncoding(): exactly these parameters and defaults, no input_shape."""
    from ztlearn.dl.layers import FeedForward, TransformerBlock, PositionalEmbedding, PositionalEncoding
    empty = inspect.Parameter.empty
    expected = {FeedForward: [('units', None), ('activation', 'gelu')],
                TransformerBlock: [('num_heads', empty), ('units', None), ('activation', 'gelu'), ('dropout', 0.0), ('causal', False),
                                   ('normalization', 'layer'), ('feed_forward', None)],
                PositionalEmbedding: [('max_length', None)],
                PositionalEncoding: []}
    for cls, want in expected.items():
        got = [(n, p.default) for n, p in inspect.signature(cls).parameters.items()]
        if cls is TransformerBlock:
            got = got[:7]
        assert got == want, cls.__name__
    for default, want in [(inspect.signature(TransformerBlock).parameters['dropout'].default, float)]:
        assert type(default) is want


@pytest.mark.parametrize('kind', ['ff', 'block', 'pemb', 'penc'])
def test_ac01_no_class_takes_an_input_shape_argument(kind):
    """AC-01 / section 4: constructing any of the four with input_shape = ... raises TypeError."""
    from ztlearn.dl import layers
    cls = getattr(layers, common.CLASS_NAME[kind])
    with pytest.raises(TypeError):
        cls(2, input_shape = (6, 8)) if kind == 'block' else cls(input_shape = (6, 8))


# ------------------------------------------------------------------ FeedForward

@pytest.mark.parametrize('dtype', common.DTYPES)
def test_ac01_feedforward_default_structure(dtype):
    """AC-01 / section 5: FeedForward() built with (6, 8): sublayers hidden (Dense), activation (Activation 'gelu'), output (Dense) named <name>/<short>, no activation argument on the Dense layers; weights (8, 32) and (32, 8), biases (1, 32) and (1, 8), dtype floatx; 4 parameters named <name>/hidden/weights, hidden/bias, output/weights, output/bias in this order; output_shape (6, 8)."""
    from ztlearn.dl.layers import Dense, Activation
    layer = build('ff', dtype = dtype)
    subs  = {s.name: s for s in layer.sublayers()}
    assert sorted(subs) == ['lyr/activation', 'lyr/hidden', 'lyr/output']
    assert type(subs['lyr/hidden']) is Dense and type(subs['lyr/output']) is Dense and type(subs['lyr/activation']) is Activation
    assert subs['lyr/hidden'].layer_activation is None and subs['lyr/output'].layer_activation is None
    assert subs['lyr/activation'].activation_name == 'gelu'
    params = layer.parameters()
    assert [p.name for p in params] == ['lyr/hidden/weights', 'lyr/hidden/bias', 'lyr/output/weights', 'lyr/output/bias']
    assert [tuple(p.value.shape) for p in params] == [(8, 32), (1, 32), (32, 8), (1, 8)]
    assert {common.dtype_name(p.value) for p in params} == {dtype}
    assert tuple(layer.output_shape) == (6, 8)


def test_ac01_feedforward_with_units_and_activation():
    """AC-01 / section 5: FeedForward(units = 5, activation = 'relu') built with (6, 8): hidden weights (8, 5), output weights (5, 8), the Activation sublayer is 'relu'."""
    layer = build('ff', units = 5, activation = 'relu')
    subs  = {s.name.split('/')[-1]: s for s in layer.sublayers()}
    assert tuple(subs['hidden'].weights.value.shape) == (8, 5) and tuple(subs['output'].weights.value.shape) == (5, 8)
    assert tuple(subs['hidden'].bias.value.shape) == (1, 5) and tuple(subs['output'].bias.value.shape) == (1, 8)
    assert subs['activation'].activation_name == 'relu'
    assert tuple(layer.output_shape) == (6, 8)


@pytest.mark.parametrize('shape, units, hidden', [((8,), None, 32), ((4, 6, 8), None, 32), ((3, 1), None, 4), ((6, 8), 1, 1), ((6, 8), 20, 20)],
                         ids = ['rank2-input', 'rank4-input', 'D1', 'units1', 'units20'])
def test_ac01_feedforward_works_on_the_last_axis_of_any_rank(shape, units, hidden):
    """AC-01 / sections 4 and 8: FeedForward built for a per-sample shape of any length from 1 acts on the last axis: hidden weights (D, u) with u = 4 * D by default, output_shape equal to input_shape."""
    layer = build('ff', shape = shape, units = units)
    subs  = {s.name.split('/')[-1]: s for s in layer.sublayers()}
    d = shape[-1]
    assert tuple(subs['hidden'].weights.value.shape) == (d, hidden) and tuple(subs['output'].weights.value.shape) == (hidden, d)
    assert tuple(layer.output_shape) == tuple(shape)


# ------------------------------------------------------------------ TransformerBlock

@pytest.mark.parametrize('dtype', common.DTYPES)
def test_ac01_block_default_structure(dtype):
    """AC-01 / section 5: TransformerBlock(2) built with (6, 8): sublayers norm_1 and norm_2 (LayerNormalization with its default eps), attention (MultiHeadAttention with 2 heads, not causal), feed_forward (FeedForward), no dropout sublayer; 16 parameters with the names of section 4, dtype floatx; output_shape (6, 8)."""
    from ztlearn.dl.layers import LayerNormalization, MultiHeadAttention, FeedForward
    layer = build('block', dtype = dtype)
    subs  = {s.name: s for s in layer.sublayers()}
    assert sorted(subs) == ['lyr/attention', 'lyr/feed_forward', 'lyr/norm_1', 'lyr/norm_2']
    assert type(subs['lyr/norm_1']) is LayerNormalization and type(subs['lyr/norm_2']) is LayerNormalization
    assert subs['lyr/norm_1'].eps == LayerNormalization().eps == subs['lyr/norm_2'].eps
    assert type(subs['lyr/attention']) is MultiHeadAttention and subs['lyr/attention'].num_heads == 2 and subs['lyr/attention'].causal is False
    assert type(subs['lyr/feed_forward']) is FeedForward
    params = layer.parameters()
    assert len(params) == 16
    assert sorted(p.name for p in params) == sorted('lyr/' + n for n in BLOCK_PARTS)
    assert {common.dtype_name(p.value) for p in params} == {dtype}
    assert tuple(layer.output_shape) == (6, 8)


def test_ac01_block_with_rms_normalization():
    """AC-01 / section 5: TransformerBlock(2, normalization = 'rms') has RMSNorm sublayers (default eps) and 14 parameters (gamma only for the norms)."""
    from ztlearn.dl.layers import RMSNorm
    layer = build('rms')
    subs  = {s.name.split('/')[-1]: s for s in layer.sublayers()}
    assert type(subs['norm_1']) is RMSNorm and type(subs['norm_2']) is RMSNorm and subs['norm_1'].eps == RMSNorm().eps
    assert len(layer.parameters()) == 14
    assert sorted(p.name for p in layer.parameters()) == sorted('lyr/' + n for n in RMS_PARTS)


def test_ac01_block_with_dropout_has_two_dropout_sublayers():
    """AC-01 / section 5: TransformerBlock(2, dropout = 0.1) has the four sublayers and dropout_1 and dropout_2 (Dropout with that rate); still 16 parameters; with dropout = 0.0 there is no dropout sublayer."""
    from ztlearn.dl.layers import Dropout
    layer = build('block', dropout = 0.1)
    subs  = {s.name: s for s in layer.sublayers()}
    assert sorted(subs) == sorted('lyr/' + n for n in ['norm_1', 'attention', 'norm_2', 'feed_forward', 'dropout_1', 'dropout_2'])
    assert type(subs['lyr/dropout_1']) is Dropout and type(subs['lyr/dropout_2']) is Dropout
    assert subs['lyr/dropout_1'].drop == 0.1 and subs['lyr/dropout_2'].drop == 0.1
    assert len(layer.parameters()) == 16
    assert not [s for s in build('block', dropout = 0.0).sublayers() if 'dropout' in s.name]


def test_ac01_block_passes_units_activation_and_causal_to_the_sublayers():
    """AC-01 / section 4: TransformerBlock(4, units = 5, activation = 'relu', causal = True) built with (6, 8): the feed-forward network has hidden weights (8, 5) and a 'relu' Activation, the attention sublayer has 4 heads and is causal."""
    layer = build('causal', heads = 4, units = 5, activation = 'relu')
    subs  = {s.name.split('/')[-1]: s for s in layer.sublayers()}
    assert subs['attention'].num_heads == 4 and subs['attention'].causal is True
    ff = {s.name.split('/')[-1]: s for s in subs['feed_forward'].sublayers()}
    assert tuple(ff['hidden'].weights.value.shape) == (8, 5) and ff['activation'].activation_name == 'relu'


@pytest.mark.parametrize('heads', [1, 2, 8])
def test_ac01_block_with_any_head_count_that_divides_the_features(heads):
    """AC-01: num_heads 1, 2 and D = 8 build, with output_shape equal to the input shape and 16 parameters."""
    layer = build('block', heads = heads)
    assert tuple(layer.output_shape) == (6, 8) and len(layer.parameters()) == 16


@pytest.mark.parametrize('kind', ['ff', 'block'])
def test_ac01_the_composites_register_no_parameter_of_their_own(kind):
    """AC-01 / section 6: parameters() is exactly the concatenation of the parameters of the sublayers (the same objects, in order), and no attribute of the layer is a Parameter."""
    from ztlearn.parameter import Parameter
    layer = build(kind)
    from_subs = [p for s in layer.sublayers() for p in s.parameters()]
    assert len(from_subs) == len(layer.parameters()) > 0
    assert all(a is b for a, b in zip(layer.parameters(), from_subs))
    assert not [k for k, v in vars(layer).items() if isinstance(v, Parameter)]


@pytest.mark.parametrize('kind', ['ff', 'block', 'pemb', 'penc'])
def test_ac01_the_layers_have_no_buffers(kind):
    """AC-01: buffers() is empty for all four layers (attention_weights is not a buffer)."""
    assert build(kind).buffers() == {}


def test_ac01_block_attention_weights_is_none_before_a_forward_pass():
    """AC-01 / FR-07: block.attention_weights is None after build and before any forward pass."""
    assert build('block').attention_weights is None


def test_ac01_block_attention_weights_is_read_only():
    """AC-01 / section 4: attention_weights of the block is read-only (assigning to it raises AttributeError)."""
    layer = build('block')
    with pytest.raises(AttributeError):
        layer.attention_weights = 1


# ------------------------------------------------------------------ positional layers

@pytest.mark.parametrize('dtype', common.DTYPES)
def test_ac01_positional_embedding_default_table(dtype):
    """AC-01 / section 5: PositionalEmbedding() built with (6, 8) has one parameter <name>/weights of shape (6, 8) and dtype floatx; output_shape (6, 8)."""
    layer = build('pemb', dtype = dtype)
    assert [p.name for p in layer.parameters()] == ['lyr/weights']
    assert tuple(layer.weights.value.shape) == (6, 8) and common.dtype_name(layer.weights.value) == dtype
    assert tuple(layer.output_shape) == (6, 8) and layer.sublayers() == []


def test_ac01_positional_embedding_with_max_length_has_a_longer_table():
    """AC-01 / section 5: PositionalEmbedding(max_length = 12) built with (6, 8) has weights (12, 8); output_shape is still (6, 8); max_length equal to T is accepted."""
    layer = build('pemb', max_length = 12)
    assert tuple(layer.weights.value.shape) == (12, 8) and tuple(layer.output_shape) == (6, 8)
    assert tuple(build('pemb', max_length = 6).weights.value.shape) == (6, 8)


def test_ac01_positional_embedding_with_a_short_max_length_raises_at_build():
    """AC-01 / sections 5 and 9: PositionalEmbedding(max_length = 4) constructs and build((6, 8)) raises ValueError naming 'max_length'; the failed build leaves no parameter."""
    from ztlearn.dl.layers import PositionalEmbedding
    common.setup('numpy', 'manual', 'float32')
    layer = PositionalEmbedding(max_length = 4)
    with pytest.raises(ValueError) as info:
        layer.build((6, 8))
    assert 'max_length' in str(info.value)
    assert layer.parameters() == []


@pytest.mark.parametrize('dtype', common.DTYPES)
def test_ac01_positional_encoding_has_no_parameters_and_no_buffers(dtype):
    """AC-01 / section 4: PositionalEncoding() built with (6, 8) has no parameter, no buffer, no sublayer, output_shape (6, 8)."""
    layer = build('penc', dtype = dtype)
    assert layer.parameters() == [] and layer.buffers() == {} and layer.sublayers() == []
    assert tuple(layer.output_shape) == (6, 8)


@pytest.mark.parametrize('kind', ['block', 'pemb', 'penc'])
@pytest.mark.parametrize('shape', [(8,), (2, 6, 8), (), (6, 8, 1, 1)], ids = repr)
def test_ac01_an_input_shape_of_another_length_than_2_raises_at_build(kind, shape):
    """AC-01 / section 4: build((8,)), build((2, 6, 8)), build(()) and build((6, 8, 1, 1)) raise ValueError naming 'input_shape' for TransformerBlock, PositionalEmbedding and PositionalEncoding."""
    common.setup('numpy', 'manual', 'float32')
    layer = common.construct(kind)
    with pytest.raises(ValueError) as info:
        layer.build(shape)
    assert 'input_shape' in str(info.value)


# ------------------------------------------------------------------ the model's init_method and containers

def eye_weights(model):
    weights = [p for p in model.parameters() if p.name.endswith('/weights')]
    assert weights
    for p in weights:
        shape = tuple(p.value.shape)
        assert np.array_equal(common.to_np(p.value), np.eye(shape[0], shape[1])), p.name
    for p in model.parameters():
        if p.name.endswith('/bias'):
            assert not np.any(common.to_np(p.value)), p.name
    return weights


def test_ac01_the_init_method_reaches_every_descendant_of_the_block_and_the_feed_forward():
    """AC-01 / FR-08: in a Sequential(init_method = 'identity') every weight matrix of TransformerBlock(2, units = 8) (six: query, key, value, output, hidden, output) and of FeedForward() ((8, 32) and (32, 8)) is the identity matrix of its shape; biases are zero."""
    from ztlearn.dl.layers import TransformerBlock, FeedForward
    from ztlearn.dl.models import Sequential
    common.setup('numpy', 'manual', 'float64')
    block = TransformerBlock(2, units = 8)
    block.input_shape = (6, 8)
    model = Sequential(init_method = 'identity')
    model.add(block)
    assert len(eye_weights(model)) == 6
    ff = FeedForward()
    ff.input_shape = (6, 8)
    model = Sequential(init_method = 'identity')
    model.add(ff)
    assert sorted(tuple(p.value.shape) for p in eye_weights(model)) == [(8, 32), (32, 8)]


def test_ac01_the_init_method_reaches_the_positional_embedding_table_like_the_embedding_table():
    """AC-01 / section 4: in a Sequential(init_method = 'identity') the table of PositionalEmbedding(max_length = 12) built with (6, 8) is eye(12, 8), as the table of an Embedding is."""
    from ztlearn.dl.layers import PositionalEmbedding, Embedding
    from ztlearn.dl.models import Sequential
    common.setup('numpy', 'manual', 'float64')
    layer = PositionalEmbedding(max_length = 12)
    layer.input_shape = (6, 8)
    model = Sequential(init_method = 'identity')
    model.add(layer)
    assert np.array_equal(common.to_np(layer.weights.value), np.eye(12, 8))
    emb = Embedding(12, 8, input_length = 6)
    model = Sequential(init_method = 'identity')
    model.add(emb)
    assert np.array_equal(common.to_np(emb.weights.value), common.to_np(layer.weights.value))


def test_ac01_the_layers_work_in_sequential_stack_and_residual_with_the_init_method():
    """AC-01 / FR-08: Residual(TransformerBlock(2)), Residual(FeedForward()) and Stack(PositionalEmbedding(), Dense(8), TransformerBlock(2)) in a Sequential(init_method = 'identity') build with the parameter names residual_1/transformerblock_1/attention/query/weights, residual_2/feedforward_1/hidden/weights, stack_1/positionalembedding_1/weights, stack_1/transformerblock_1/..., and every weight matrix is an identity matrix; the Sequential adds no Activation layer after them."""
    from ztlearn.dl.layers import Residual, Stack, Dense, TransformerBlock, FeedForward, PositionalEmbedding
    from ztlearn.dl.models import Sequential
    common.setup('numpy', 'manual', 'float64')
    model = Sequential(init_method = 'identity')
    model.add(Residual(TransformerBlock(2), input_shape = (6, 8)))
    model.add(Residual(FeedForward()))
    model.add(Stack(PositionalEmbedding(), Dense(8), TransformerBlock(2)))
    assert len(model.layers) == 3
    names = {p.name for p in model.parameters()}
    for want in ['residual_1/transformerblock_1/attention/query/weights', 'residual_1/transformerblock_1/feed_forward/hidden/weights',
                 'residual_2/feedforward_1/hidden/weights', 'residual_2/feedforward_1/output/bias', 'stack_1/positionalembedding_1/weights',
                 'stack_1/dense_1/weights', 'stack_1/transformerblock_1/norm_1/gamma', 'stack_1/transformerblock_1/feed_forward/output/weights']:
        assert want in names, want
    assert len(names) == len(model.parameters())
    eye_weights(model)
    out = common.to_np(model.forward(common.as_input(common.gaussian((2, 6, 8), 3)), False))
    assert out.shape == (2, 6, 8) and np.all(np.isfinite(out))


def test_ac01_no_activation_layer_is_appended_after_the_layers_in_a_sequential():
    """AC-01 / section 4: adding FeedForward(activation = 'relu') and TransformerBlock(2, activation = 'relu') to a Sequential adds exactly one layer each (no Activation layer), named feedforward_1 and transformerblock_1; PositionalEmbedding and PositionalEncoding are named positionalembedding_1 and positionalencoding_1."""
    from ztlearn.dl.layers import FeedForward, TransformerBlock, PositionalEmbedding, PositionalEncoding
    from ztlearn.dl.models import Sequential
    common.setup('numpy', 'manual', 'float32')
    first = FeedForward(activation = 'relu')
    first.input_shape = (6, 8)
    model = Sequential()
    model.add(first)
    model.add(TransformerBlock(2, activation = 'relu'))
    model.add(PositionalEmbedding())
    model.add(PositionalEncoding())
    assert [l.name for l in model.layers] == ['feedforward_1', 'transformerblock_1', 'positionalembedding_1', 'positionalencoding_1']


def test_ac01_two_blocks_in_a_model_have_unique_parameter_names():
    """AC-01: two TransformerBlock layers in one Sequential give 32 parameter names, all unique, with the prefixes transformerblock_1/ and transformerblock_2/."""
    from ztlearn.dl.layers import TransformerBlock
    from ztlearn.dl.models import Sequential
    common.setup('numpy', 'manual', 'float32')
    first = TransformerBlock(2)
    first.input_shape = (6, 8)
    model = Sequential()
    model.add(first)
    model.add(TransformerBlock(2))
    names = [p.name for p in model.parameters()]
    assert len(names) == len(set(names)) == 32
    assert {n.split('/')[0] for n in names} == {'transformerblock_1', 'transformerblock_2'}


# ------------------------------------------------------------------ errors (sections 4 and 9)

BAD_UNITS = [0, -3, 1.5, True, False, '8', [4]]


@pytest.mark.parametrize('kind', ['ff', 'block'])
@pytest.mark.parametrize('units', BAD_UNITS, ids = repr)
def test_ac01_invalid_units_raise_value_error_from_the_constructor(kind, units):
    """AC-01 / section 9: units = 0 / -3 / 1.5 / True / False / '8' / [4] raises ValueError naming 'units' from the constructor of FeedForward and TransformerBlock (a bool is not accepted)."""
    with pytest.raises(ValueError) as info:
        common.construct(kind, units = units)
    assert 'units' in str(info.value)


@pytest.mark.parametrize('kind', ['ff', 'block'])
@pytest.mark.parametrize('units', [None, 1, 4, 64])
def test_ac01_valid_units_are_accepted(kind, units):
    """AC-01: units None or an integer of at least 1 is accepted."""
    common.construct(kind, units = units)


@pytest.mark.parametrize('kind', ['ff', 'block'])
@pytest.mark.parametrize('activation', ['no_such_activation', ''], ids = repr)
def test_ac01_an_unknown_activation_raises_value_error_from_the_constructor(kind, activation):
    """AC-01 / section 9: an unknown activation name raises ValueError naming 'activation' from the constructor of FeedForward and of TransformerBlock (not the bare Exception of the registry)."""
    with pytest.raises(ValueError) as info:
        common.construct(kind, activation = activation)
    assert 'activation' in str(info.value)


@pytest.mark.parametrize('kind', ['ff', 'block'])
@pytest.mark.parametrize('activation', ['gelu', 'relu', 'silu', 'tanh', 'sigmoid'])
def test_ac01_registered_activation_names_are_accepted(kind, activation):
    """AC-01: a name registered in ActivationFunction is accepted."""
    common.construct(kind, activation = activation)


@pytest.mark.parametrize('num_heads', [0, -2, 1.5, '2', None, [2], True, False], ids = repr)
def test_ac01_invalid_num_heads_raise_value_error_from_the_constructor(num_heads):
    """AC-01 / section 9: TransformerBlock(num_heads = 0 / -2 / 1.5 / '2' / None / [2] / True / False) raises ValueError naming 'num_heads'."""
    from ztlearn.dl.layers import TransformerBlock
    with pytest.raises(ValueError) as info:
        TransformerBlock(num_heads)
    assert 'num_heads' in str(info.value)


def test_ac01_num_heads_that_does_not_divide_the_features_raises_at_build_not_in_the_constructor():
    """AC-01 / section 5: TransformerBlock(3) constructs and build((6, 8)) raises ValueError naming 'num_heads'; build((6, 9)) works; TransformerBlock(16).build((6, 8)) raises; the failed build leaves no parameter and no sublayer."""
    from ztlearn.dl.layers import TransformerBlock
    common.setup('numpy', 'manual', 'float32')
    layer = TransformerBlock(3)
    with pytest.raises(ValueError) as info:
        layer.build((6, 8))
    assert 'num_heads' in str(info.value)
    assert layer.parameters() == [] and layer.sublayers() == []
    TransformerBlock(3).build((6, 9))
    with pytest.raises(ValueError):
        TransformerBlock(16).build((6, 8))


@pytest.mark.parametrize('dropout', [-0.1, 1.0, 1.5, True, False, '0.1', None, [0.1], float('nan')], ids = repr)
def test_ac01_invalid_dropout_raises_value_error_from_the_constructor(dropout):
    """AC-01 / section 4: dropout = -0.1 / 1.0 / 1.5 / True / False / '0.1' / None / [0.1] / nan raises ValueError naming 'dropout' (0 <= dropout < 1, a real number, not a bool)."""
    from ztlearn.dl.layers import TransformerBlock
    with pytest.raises(ValueError) as info:
        TransformerBlock(2, dropout = dropout)
    assert 'dropout' in str(info.value)


@pytest.mark.parametrize('dropout', [0.0, 0.1, 0.5, 0.999])
def test_ac01_valid_dropout_is_accepted(dropout):
    """AC-01: dropout 0.0, 0.1, 0.5 and 0.999 is accepted."""
    from ztlearn.dl.layers import TransformerBlock
    TransformerBlock(2, dropout = dropout)


@pytest.mark.parametrize('causal', [1, 0, 'yes', None, 1.0], ids = repr)
def test_ac01_causal_that_is_not_a_bool_raises_value_error_from_the_constructor(causal):
    """AC-01 / section 4: causal = 1 / 0 / 'yes' / None / 1.0 raises ValueError naming 'causal'."""
    from ztlearn.dl.layers import TransformerBlock
    with pytest.raises(ValueError) as info:
        TransformerBlock(2, causal = causal)
    assert 'causal' in str(info.value)


@pytest.mark.parametrize('normalization', ['batch', 'LAYER', 'Rms', None, 1, ''], ids = repr)
def test_ac01_an_unknown_normalization_raises_value_error_from_the_constructor(normalization):
    """AC-01 / section 4: normalization other than 'layer' or 'rms' raises ValueError naming 'normalization'."""
    from ztlearn.dl.layers import TransformerBlock
    with pytest.raises(ValueError) as info:
        TransformerBlock(2, normalization = normalization)
    assert 'normalization' in str(info.value)


@pytest.mark.parametrize('max_length', [0, -1, 1.5, True, False, '6', [3]], ids = repr)
def test_ac01_invalid_max_length_raises_value_error_from_the_constructor(max_length):
    """AC-01 / section 9: PositionalEmbedding(max_length = 0 / -1 / 1.5 / True / False / '6' / [3]) raises ValueError naming 'max_length'."""
    from ztlearn.dl.layers import PositionalEmbedding
    with pytest.raises(ValueError) as info:
        PositionalEmbedding(max_length = max_length)
    assert 'max_length' in str(info.value)


@pytest.mark.parametrize('kind', ['ff', 'block', 'pemb', 'penc'])
def test_ac01_the_layer_can_be_rebuilt_with_another_feature_size(kind):
    """AC-01: a second build with (5, 4) after (6, 8) replaces the sublayers and parameters (the number of parameters is unchanged, shapes follow D = 4) and output_shape is (5, 4)."""
    layer = build(kind)
    count = len(layer.parameters())
    layer.build((5, 4))
    assert len(layer.parameters()) == count and tuple(layer.output_shape) == (5, 4)
    if kind == 'pemb':
        assert tuple(layer.weights.value.shape) == (5, 4)
    if kind == 'ff':
        assert tuple(layer.parameters()[0].value.shape) == (4, 16)
