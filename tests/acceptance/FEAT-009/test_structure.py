# -*- coding: utf-8 -*-
"""FEAT-009 AC-01: structure of MixtureOfExperts (export, signature, sublayers, parameter names and shapes, no own parameter, output shape,
own backward, the model's init_method, freezing, two layers in one model)."""

import inspect

import numpy as np
import pytest

import f9common as common

D = 4


def test_ac01_the_class_is_exported_from_both_packages_and_is_a_layer_in_the_new_module():
    """AC-01 / section 4: MixtureOfExperts is exported from ztlearn.dl.layers and from ztlearn.dl.layers.transformer (the same class), is a Layer subclass and is defined in ztlearn/dl/layers/transformer/mixture.py."""
    import importlib
    from ztlearn.dl import layers
    from ztlearn.dl.layers import Layer
    cls = getattr(layers, 'MixtureOfExperts')
    assert inspect.isclass(cls) and issubclass(cls, Layer)
    assert getattr(importlib.import_module('ztlearn.dl.layers.transformer'), 'MixtureOfExperts') is cls
    assert cls.__module__ == 'ztlearn.dl.layers.transformer.mixture'


def test_ac01_constructor_signature_and_defaults():
    """AC-01 / section 4: MixtureOfExperts(num_experts, top_k = None, units = None, activation = 'gelu'): exactly these parameters and defaults, no input_shape."""
    cls   = common.moe_class()
    empty = inspect.Parameter.empty
    got   = [(n, p.default) for n, p in inspect.signature(cls).parameters.items()]
    assert got == [('num_experts', empty), ('top_k', None), ('units', None), ('activation', 'gelu')]
    with pytest.raises(TypeError):
        cls(2, input_shape = (3, 4))


def test_ac01_the_class_defines_its_own_backward():
    """AC-01 / FR-04: MixtureOfExperts defines its own backward (it is in the class dictionary, not inherited from Layer)."""
    assert 'backward' in vars(common.moe_class())


@pytest.mark.parametrize('shape', [(D,), (3, D), (2, 3, D)], ids = ['rank2', 'rank3', 'rank4'])
@pytest.mark.parametrize('dtype', common.DTYPES)
def test_ac01_output_shape_equals_input_shape_for_ranks_2_to_4(shape, dtype):
    """AC-01 / FR-01: built for a per-sample shape (D,), (T, D) or (A, T, D) (inputs of rank 2, 3, 4) the layer has output_shape == input_shape, and the forward output has the shape of the input and the dtype floatx."""
    common.setup('numpy', 'manual', dtype)
    layer = common.build_moe(3, shape = shape)
    assert tuple(layer.input_shape) == shape and tuple(layer.output_shape) == shape
    x = common.gaussian((2,) + shape, 5)
    assert common.forward_np(layer, x).shape == x.shape
    assert common.forward_np(layer, x).dtype.name == dtype


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('units', [None, 7])
def test_ac01_sublayers_parameter_names_and_shapes(backend_name, units):
    """AC-01 / FR-03 / section 4: after build((6, D)) as 'lyr' the sublayers are, in this order, gate (Dense) and expert_0, expert_1, expert_2 (FeedForward), named lyr/<short>; the parameters are in this order lyr/gate/weights (D, E), lyr/gate/bias (1, E), then for each expert lyr/expert_<i>/hidden/weights (D, u), hidden/bias (1, u), output/weights (u, D), output/bias (1, D), with u = 4 * D when units is None; nothing else (no Activation sublayer of the layer itself)."""
    common.setup(backend_name, 'manual', 'float64')
    from ztlearn.dl.layers import Dense, FeedForward
    layer = common.build_moe(3, units = units)
    u = 4 * D if units is None else units
    subs = layer.sublayers()
    assert [s.name for s in subs] == ['lyr/gate', 'lyr/expert_0', 'lyr/expert_1', 'lyr/expert_2']
    assert type(subs[0]) is Dense and all(type(s) is FeedForward for s in subs[1:])
    want = [('lyr/gate/weights', (D, 3)), ('lyr/gate/bias', (1, 3))]
    for i in range(3):
        want += [('lyr/expert_{}/hidden/weights'.format(i), (D, u)), ('lyr/expert_{}/hidden/bias'.format(i), (1, u)),
                 ('lyr/expert_{}/output/weights'.format(i), (u, D)), ('lyr/expert_{}/output/bias'.format(i), (1, D))]
    assert [(p.name, tuple(p.value.shape)) for p in layer.parameters()] == want


def test_ac01_the_layer_owns_no_parameter_all_are_those_of_its_sublayers():
    """AC-01 / FR-03: parameters() of the layer equals, in order, the concatenation of the parameters() of its sublayers (the layer holds no parameter of its own)."""
    common.setup('numpy', 'manual', 'float64')
    layer = common.build_moe(4)
    joined = [p for s in layer.sublayers() for p in s.parameters()]
    assert len(layer.parameters()) == len(joined) == 2 + 4 * 4
    assert all(a is b for a, b in zip(layer.parameters(), joined))
    assert layer.buffers() == {}


def test_ac01_the_experts_are_distinct_layers_with_their_own_initial_weights():
    """AC-01 / FR-01: the experts are separate FeedForward instances and, with the model's initializer, start with different weights (the gate bias starts as the initializer of Dense gives)."""
    from ztlearn.dl.layers import Dense
    from ztlearn.dl.models import Sequential
    common.setup('numpy', 'manual', 'float64', seed = 5)
    layer = common.moe_class()(3)
    model = Sequential(init_method = 'he_uniform')
    layer.input_shape = (3, D)
    model.add(layer)
    experts = layer.sublayers()[1:]
    assert len({id(e) for e in experts}) == 3
    hidden = [common.to_np(e.parameters()[0].value) for e in experts]
    assert not np.array_equal(hidden[0], hidden[1]) and not np.array_equal(hidden[1], hidden[2])


def test_ac01_the_models_init_method_reaches_the_sublayers():
    """AC-01 / FR-03: Sequential(init_method = 'ones') gives every weight matrix of the gate and of every expert the value 1 (the initializer reaches the sublayers), and 'zeros' gives 0."""
    from ztlearn.dl.models import Sequential
    for method, value in (('ones', 1.0), ('zeros', 0.0)):
        common.setup('numpy', 'manual', 'float64')
        layer = common.moe_class()(2, top_k = 1)
        layer.input_shape = (3, D)
        model = Sequential(init_method = method)
        model.add(layer)
        weights = [p for p in model.parameters() if p.name.endswith('/weights')]
        assert len(weights) == 1 + 2 * 2
        assert all(np.all(common.to_np(p.value) == value) for p in weights), method


def test_ac01_adding_the_layer_to_a_model_adds_no_activation_layer_and_names_it_by_its_class():
    """AC-01 / FR-03: Sequential.add of the layer appends exactly one top-level layer, named mixtureofexperts_<n>, and all_layers() of the model lists the layer, its gate and its experts with their sublayers."""
    from ztlearn.dl.layers import Dense
    from ztlearn.dl.models import Sequential
    common.setup('numpy', 'manual', 'float64')
    model = Sequential(init_method = 'he_uniform')
    model.add(Dense(D, input_shape = (3, 5)))
    model.add(common.moe_class()(2))
    assert len(model.layers) == 2
    assert model.layers[1].name.startswith('mixtureofexperts_')
    names = [l.name for l in model.all_layers()]
    moe   = model.layers[1].name
    for sub in ('gate', 'expert_0', 'expert_1', 'expert_0/hidden', 'expert_1/output'):
        assert '{}/{}'.format(moe, sub) in names, sub


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac01_freezing_covers_the_gate_and_every_expert_and_can_be_undone(backend_name):
    """AC-01 / section 8: layer.trainable = False makes every parameter of the gate and of every expert not trainable, trainable = True makes them trainable again."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.build_moe(3)
    assert all(p.trainable for p in layer.parameters())
    layer.trainable = False
    assert layer.parameters() and not any(p.trainable for p in layer.parameters())
    assert not any(s.trainable for s in layer.iter_layers())
    layer.trainable = True
    assert all(p.trainable for p in layer.parameters())


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac01_a_frozen_layer_still_passes_the_gradient_to_its_input_and_sets_no_parameter_gradient(backend_name):
    """AC-01 / section 8: after trainable = False the backward pass returns the same input gradient as before freezing, and no parameter of the layer gets a gradient (they stay None)."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.build_moe(3, top_k = 2)
    x, r  = common.gaussian((2, 3, D), 9), common.gaussian((2, 3, D), 10)
    _, dx, pg = common.manual_pass(layer, x, r)
    assert all(g is not None for g in pg.values())
    layer.trainable = False
    _, dx_frozen, pg_frozen = common.manual_pass(layer, x, r)
    common.assert_close(dx_frozen, dx, 1e-12, 'dx of the frozen layer')
    assert all(g is None for g in pg_frozen.values())


def test_ac01_two_layers_in_one_model_have_distinct_parameter_names_and_the_model_compiles():
    """AC-01 / section 8: two MixtureOfExperts layers in one Sequential have disjoint parameter names, all names are unique, and compile accepts the model; so do two TransformerBlocks with a MixtureOfExperts."""
    from ztlearn.dl.layers import Dense, TransformerBlock
    from ztlearn.dl.models import Sequential
    common.setup('numpy', 'manual', 'float64')
    moe = common.moe_class()
    model = Sequential(init_method = 'he_uniform')
    model.add(Dense(D, input_shape = (3, 5)))
    model.add(moe(2))
    model.add(moe(3, top_k = 2))
    model.compile(loss = 'mse', optimizer = 'sgd')
    names = [p.name for p in model.parameters()]
    assert len(names) == len(set(names))
    first, second = model.layers[1].name, model.layers[2].name
    assert first != second and any(n.startswith(first + '/') for n in names) and any(n.startswith(second + '/') for n in names)

    model = Sequential(init_method = 'he_uniform')
    model.add(Dense(D, input_shape = (3, 5)))
    for _ in range(2):
        model.add(TransformerBlock(2, feed_forward = moe(2, top_k = 1)))
    model.compile(loss = 'mse', optimizer = 'sgd')
    names = [p.name for p in model.parameters()]
    assert len(names) == len(set(names))
    assert sum(1 for n in names if n.endswith('/feed_forward/gate/weights')) == 2
