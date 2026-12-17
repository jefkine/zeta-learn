# -*- coding: utf-8 -*-
"""FEAT-005 AC-04: structure of Attention and MultiHeadAttention: exports, constructor signatures, sublayers and parameter names,
shapes, dtype, output_shape, attention_weights before a forward pass, the model's init_method, no parameter outside the Dense
sublayers, every error of section 9 raised where section 4 says."""

import importlib
import inspect

import numpy as np
import pytest

import f5common as common

SUBS = {'attn': ['query', 'key', 'value'], 'mha': ['query', 'key', 'value', 'output']}


def build(kind, shape = (6, 8), heads = 2, units = None, causal = False, dtype = 'float32', name = None):
    common.setup('numpy', 'manual', dtype)
    cls   = common.layer_class(kind)
    layer = cls(units = units, causal = causal) if kind == 'attn' else cls(heads, causal = causal)
    if name:
        layer.name = name
    layer.build(shape)
    return layer


# ------------------------------------------------------------------ exports and signatures

@pytest.mark.parametrize('kind', common.KINDS)
def test_ac04_the_class_is_an_exported_layer_subclass_in_the_new_package(kind):
    """AC-04: ztlearn.dl.layers exports the class, a Layer subclass that lives in ztlearn.dl.layers.attention (the package is importable and exports it too)."""
    from ztlearn.dl import layers
    name = common.CLASS_NAME[kind]
    cls  = getattr(layers, name)
    assert inspect.isclass(cls) and issubclass(cls, layers.Layer) and cls is not layers.Layer
    assert cls.__module__.startswith('ztlearn.dl.layers.attention')
    package = importlib.import_module('ztlearn.dl.layers.attention')
    assert getattr(package, name) is cls


def test_ac04_each_class_has_its_own_module_and_its_own_backward():
    """AC-04 / FR-08: the two classes live in different modules of the package (one module per class) and each defines its own backward."""
    from ztlearn.dl.layers import Attention, MultiHeadAttention
    assert Attention.__module__ != MultiHeadAttention.__module__
    assert 'backward' in Attention.__dict__ and 'backward' in MultiHeadAttention.__dict__


def test_ac04_constructor_signatures_and_defaults():
    """AC-04: Attention(units = None, causal = False): exactly these parameters (no activation, no input_shape), these defaults. MultiHeadAttention(num_heads, causal = False): the first two parameters and their defaults are these, and arguments added after causal (FEAT-012 adds rotary) are tolerated."""
    from ztlearn.dl.layers import Attention, MultiHeadAttention
    a = inspect.signature(Attention).parameters
    assert list(a) == ['units', 'causal'] and a['units'].default is None and a['causal'].default is False
    m = inspect.signature(MultiHeadAttention).parameters
    assert list(m)[:2] == ['num_heads', 'causal'] and m['num_heads'].default is inspect.Parameter.empty and m['causal'].default is False


# ------------------------------------------------------------------ sublayers, names, shapes

@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac04_sublayers_are_dense_layers_without_activation_named_after_the_layer(kind, dtype):
    """AC-04: built with (6, 8) the layer has Dense sublayers query, key, value (and output for multi-head) without activation, named <layer name>/<short name>, with weights (8, 8), bias (1, 8), of dtype floatx; 6 parameters (8 for multi-head) named <layer name>/<sub>/weights and /bias."""
    from ztlearn.dl.layers import Dense
    layer = build(kind, dtype = dtype, name = 'att')
    subs  = layer.sublayers()
    assert sorted(s.name for s in subs) == sorted('att/' + n for n in SUBS[kind])
    for s in subs:
        assert type(s) is Dense and s.layer_activation is None
        assert tuple(s.weights.value.shape) == (8, 8) and tuple(s.bias.value.shape) == (1, 8)
    params = layer.parameters()
    assert len(params) == 2 * len(SUBS[kind])
    assert sorted(p.name for p in params) == sorted('att/{}/{}'.format(n, w) for n in SUBS[kind] for w in ('weights', 'bias'))
    assert {common.dtype_name(p.value) for p in params} == {dtype}


def test_ac04_the_default_layer_name_is_the_class_name_in_lower_case():
    """AC-04: an unnamed layer is called 'attention' / 'multiheadattention' and its sublayers 'attention/query', ..."""
    assert sorted(s.name for s in build('attn').sublayers()) == ['attention/key', 'attention/query', 'attention/value']
    assert sorted(s.name for s in build('mha').sublayers()) == ['multiheadattention/key', 'multiheadattention/output',
                                                                'multiheadattention/query', 'multiheadattention/value']


@pytest.mark.parametrize('kind, kwargs, output', [('attn', {}, (6, 8)), ('attn', {'units': 4}, (6, 4)), ('attn', {'units': 11}, (6, 11)),
                                                  ('mha', {'heads': 2}, (6, 8)), ('mha', {'heads': 8}, (6, 8)), ('mha', {'heads': 1}, (6, 8))])
def test_ac04_output_shape_and_kernel_shapes(kind, kwargs, output):
    """AC-04: Attention() built with (6, 8) has output_shape (6, 8) and (8, 8) kernels; Attention(units = u) has (8, u) kernels (query, key, value) and output_shape (6, u); MultiHeadAttention(h) has output_shape (6, 8) and four (8, 8) kernels."""
    layer = build(kind, **kwargs)
    assert tuple(layer.output_shape) == output
    for s in layer.sublayers():
        assert tuple(s.weights.value.shape) == (8, output[1] if kind == 'attn' else 8)
        assert tuple(s.bias.value.shape) == (1, output[1] if kind == 'attn' else 8)


def test_ac04_attention_with_one_feature():
    """AC-04 (section 8): Attention() built with (3, 1) has (1, 1) kernels and output_shape (3, 1)."""
    layer = build('attn', shape = (3, 1))
    assert tuple(layer.output_shape) == (3, 1)
    assert all(tuple(s.weights.value.shape) == (1, 1) for s in layer.sublayers())


@pytest.mark.parametrize('kind', common.KINDS)
def test_ac04_attention_weights_is_none_before_the_first_forward_pass(kind):
    """AC-04 / FR-07: attention_weights is None after build and before any forward pass."""
    assert build(kind).attention_weights is None


@pytest.mark.parametrize('kind', common.KINDS)
def test_ac04_no_parameter_is_held_outside_the_dense_sublayers(kind):
    """AC-04: parameters() of the layer is exactly the concatenation of the parameters of its Dense sublayers (the same objects, in order), and no attribute of the layer is a Parameter."""
    from ztlearn.parameter import Parameter
    layer = build(kind)
    from_subs = [p for s in layer.sublayers() for p in s.parameters()]
    assert len(from_subs) == len(layer.parameters())
    assert all(a is b for a, b in zip(layer.parameters(), from_subs))
    assert not [k for k, v in vars(layer).items() if isinstance(v, Parameter)]


@pytest.mark.parametrize('kind', common.KINDS)
def test_ac04_the_layer_has_no_buffers(kind):
    """AC-04 / FR-07: attention_weights is not a buffer: buffers() is empty."""
    assert build(kind).buffers() == {}


# ------------------------------------------------------------------ init_method

@pytest.mark.parametrize('kind', common.KINDS)
def test_ac04_the_models_init_method_reaches_the_sublayers(kind):
    """AC-04: in a Sequential(init_method = 'identity') every (8, 8) kernel of the sublayers is the identity matrix (the initializer of the model was used); the biases are zero."""
    from ztlearn.dl.models import Sequential
    common.setup('numpy', 'manual', 'float64')
    layer = common.layer_class(kind)() if kind == 'attn' else common.layer_class(kind)(2)
    layer.input_shape = (6, 8)
    model = Sequential(init_method = 'identity')
    model.add(layer)
    assert len(layer.sublayers()) == len(SUBS[kind])
    for s in layer.sublayers():
        assert np.array_equal(common.to_np(s.weights.value), np.eye(8)), s.name
        assert not np.any(common.to_np(s.bias.value)), s.name


@pytest.mark.parametrize('kind', common.KINDS)
def test_ac04_the_init_method_reaches_sublayers_inside_a_residual_and_a_stack(kind):
    """AC-04: Residual(attention) and Stack(Dense, attention) in a Sequential(init_method = 'identity'): the attention kernels are identity matrices, the layers are named residual_1/<class>_1 and stack_1/<class>_2, and the parameter names have the form of section 4."""
    from ztlearn.dl.layers import Residual, Stack, Dense
    from ztlearn.dl.models import Sequential
    common.setup('numpy', 'manual', 'float64')
    make = lambda: common.layer_class(kind)() if kind == 'attn' else common.layer_class(kind)(2)
    cname = common.CLASS_NAME[kind].lower()
    model = Sequential(init_method = 'identity')
    model.add(Residual(make(), input_shape = (6, 8)))
    model.add(Stack(Dense(8), make()))
    names = sorted(p.name for p in model.parameters() if '/' + cname + '_' in p.name)
    expect = sorted('{}/{}_{}/{}/{}'.format(outer, cname, n, sub, w) for outer, n in (('residual_1', 1), ('stack_1', 1))
                    for sub in SUBS[kind] for w in ('weights', 'bias'))
    assert names == expect
    for p in model.parameters():
        if p.name.endswith('/weights') and '/' + cname + '_' in p.name:
            assert np.array_equal(common.to_np(p.value), np.eye(8)), p.name


# ------------------------------------------------------------------ errors (section 9)

@pytest.mark.parametrize('units', [0, -3, 1.5, True, False, '8', [4]], ids = repr)
def test_ac04_invalid_units_raise_value_error_from_the_constructor(units):
    """AC-04 / section 9: Attention(units = 0 / -3 / 1.5 / True / False / '8' / [4]) raises ValueError naming 'units' (a bool is not accepted)."""
    from ztlearn.dl.layers import Attention
    with pytest.raises(ValueError) as info:
        Attention(units = units)
    assert 'units' in str(info.value)


@pytest.mark.parametrize('units', [None, 1, 4, 64])
def test_ac04_valid_units_are_accepted(units):
    """AC-04: units None or an integer of at least 1 is accepted by the constructor."""
    from ztlearn.dl.layers import Attention
    Attention(units = units)


@pytest.mark.parametrize('num_heads', [0, -2, 1.5, '2', None, [2]], ids = repr)
def test_ac04_invalid_num_heads_raise_value_error_from_the_constructor(num_heads):
    """AC-04 / section 9: MultiHeadAttention(num_heads = 0 / -2 / 1.5 / '2' / None / [2]) raises ValueError naming 'num_heads'."""
    from ztlearn.dl.layers import MultiHeadAttention
    with pytest.raises(ValueError) as info:
        MultiHeadAttention(num_heads)
    assert 'num_heads' in str(info.value)


@pytest.mark.parametrize('causal', [1, 0, 'yes', None, 1.0], ids = repr)
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac04_causal_that_is_not_a_bool_raises_value_error_from_the_constructor(kind, causal):
    """AC-04 / section 9: causal = 1 / 0 / 'yes' / None / 1.0 raises ValueError naming 'causal' from the constructor of either class."""
    cls = common.layer_class(kind)
    with pytest.raises(ValueError) as info:
        cls(causal = causal) if kind == 'attn' else cls(2, causal = causal)
    assert 'causal' in str(info.value)


@pytest.mark.parametrize('causal', [True, False])
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac04_causal_bools_are_accepted(kind, causal):
    """AC-04: causal = True and False are accepted."""
    cls = common.layer_class(kind)
    cls(causal = causal) if kind == 'attn' else cls(2, causal = causal)


def test_ac04_num_heads_that_does_not_divide_the_feature_size_raises_at_build_not_in_the_constructor():
    """AC-04 / section 9: MultiHeadAttention(3) constructs, and build((6, 8)) raises ValueError naming 'num_heads'; build((6, 9)) works; MultiHeadAttention(16).build((6, 8)) raises."""
    from ztlearn.dl.layers import MultiHeadAttention
    common.setup('numpy', 'manual', 'float32')
    layer = MultiHeadAttention(3)
    with pytest.raises(ValueError) as info:
        layer.build((6, 8))
    assert 'num_heads' in str(info.value)
    MultiHeadAttention(3).build((6, 9))
    with pytest.raises(ValueError):
        MultiHeadAttention(16).build((6, 8))


@pytest.mark.parametrize('shape', [(8,), (2, 6, 8), (), (6, 8, 1, 1)], ids = repr)
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac04_an_input_shape_of_another_length_than_2_raises_at_build(kind, shape):
    """AC-04 / section 9: build((8,)), build((2, 6, 8)) and other input shapes whose length is not 2 raise ValueError naming 'input_shape'."""
    common.setup('numpy', 'manual', 'float32')
    cls   = common.layer_class(kind)
    layer = cls() if kind == 'attn' else cls(2)
    with pytest.raises(ValueError) as info:
        layer.build(shape)
    assert 'input_shape' in str(info.value)


def test_ac04_a_failed_build_leaves_no_parameter_behind():
    """AC-04: after a build that raised for num_heads, the layer has no parameters and no sublayers (as for every layer)."""
    from ztlearn.dl.layers import MultiHeadAttention
    common.setup('numpy', 'manual', 'float32')
    layer = MultiHeadAttention(3)
    with pytest.raises(ValueError):
        layer.build((6, 8))
    assert layer.parameters() == [] and layer.sublayers() == []


@pytest.mark.parametrize('kind', common.KINDS)
def test_ac04_the_layer_can_be_rebuilt_with_another_feature_size(kind):
    """AC-04: a second build with (5, 4) after (6, 8) replaces the sublayers with (4, 4) kernels and output_shape (5, 4)."""
    layer = build(kind)
    layer.build((5, 4))
    assert len(layer.parameters()) == 2 * len(SUBS[kind])
    assert all(tuple(s.weights.value.shape) == (4, 4) for s in layer.sublayers())
    assert tuple(layer.output_shape) == (5, 4)
