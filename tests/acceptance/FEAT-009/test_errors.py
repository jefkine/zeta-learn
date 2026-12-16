# -*- coding: utf-8 -*-
"""FEAT-009 AC-09: every error case of spec section 9 raises ValueError whose message names the argument (or is the existing build_sublayer message)."""

import numpy as np
import pytest

import f9common as common
from ztlearn.dl.layers import Layer

D, T = 4, 5


class WiderOutput(Layer):
    """ a test-local layer whose output_shape differs from its input shape (one more feature) """

    @property
    def output_shape(self):
        return tuple(self.input_shape[:-1]) + (self.input_shape[-1] + 1,)

    def forward(self, inputs, training = False):
        return inputs


def moe(*args, **kwargs):
    return common.moe_class()(*args, **kwargs)


# ------------------------------------------------------------------ MixtureOfExperts, at construction

@pytest.mark.parametrize('value', [0, -1, 2.5, True, False, '3', None, [2], 1.0], ids = repr)
def test_ac09_num_experts_must_be_an_integer_of_at_least_1(value):
    """AC-09 / section 9: num_experts that is not an integer of at least 1 (0, -1, 2.5, 1.0, a bool, a string, None, a list) raises ValueError naming num_experts."""
    with pytest.raises(ValueError, match = 'num_experts'):
        moe(value)


@pytest.mark.parametrize('value', [0, -1, 1.5, 2.0, True, '2', [1]], ids = repr)
def test_ac09_top_k_must_be_none_or_an_integer_of_at_least_1(value):
    """AC-09 / section 9: top_k that is not None or an integer of at least 1 (0, -1, 1.5, 2.0, a bool, a string, a list) raises ValueError naming top_k."""
    with pytest.raises(ValueError, match = 'top_k'):
        moe(4, top_k = value)


@pytest.mark.parametrize('num_experts, top_k', [(4, 5), (1, 2), (3, 100)])
def test_ac09_top_k_larger_than_num_experts_is_rejected(num_experts, top_k):
    """AC-09 / section 9: top_k > num_experts raises ValueError naming top_k."""
    with pytest.raises(ValueError, match = 'top_k'):
        moe(num_experts, top_k = top_k)


@pytest.mark.parametrize('value', [0, -3, 2.5, True, '8'], ids = repr)
def test_ac09_units_is_rejected_as_feed_forward_rejects_it(value):
    """AC-09 / section 9: units that is not None or an integer of at least 1 raises ValueError naming units."""
    with pytest.raises(ValueError, match = 'units'):
        moe(2, units = value)


@pytest.mark.parametrize('value', ['nope', 3, None, ['gelu']], ids = repr)
def test_ac09_activation_is_rejected_as_feed_forward_rejects_it(value):
    """AC-09 / section 9: an activation that is not the name of a registered activation raises ValueError naming activation."""
    with pytest.raises(ValueError, match = 'activation'):
        moe(2, activation = value)


@pytest.mark.parametrize('kwargs', [dict(num_experts = 1), dict(num_experts = 4, top_k = 4), dict(num_experts = 4, top_k = 1, units = 1),
                                    dict(num_experts = 2, top_k = None, units = None, activation = 'tanh')], ids = repr)
def test_ac09_valid_arguments_are_accepted(kwargs):
    """AC-09 (control): num_experts = 1, top_k = num_experts, units = 1 and an explicit None / activation construct without error."""
    layer = moe(**kwargs)
    assert layer is not None


# ------------------------------------------------------------------ TransformerBlock, at construction

def block(**kwargs):
    from ztlearn.dl.layers import TransformerBlock
    return TransformerBlock(2, **kwargs)


@pytest.mark.parametrize('value', ['moe', 'MixtureOfExperts', 3, 2.5, True, [1], {'a': 1}, 'class'], ids = ['str', 'name', 'int', 'float', 'bool', 'list', 'dict', 'class'])
def test_ac09_feed_forward_must_be_none_or_a_layer_instance(value):
    """AC-09 / section 9: feed_forward that is a string, a number, a bool, a list, a dict or a class (not an instance) raises ValueError naming feed_forward, at construction."""
    if value == 'class':
        value = common.moe_class()
    with pytest.raises(ValueError, match = 'feed_forward'):
        block(feed_forward = value)


def test_ac09_a_layer_class_that_is_not_an_instance_is_rejected_for_other_layers_too():
    """AC-09 / section 9: the class Dense (a class, not an instance) raises ValueError naming feed_forward."""
    from ztlearn.dl.layers import Dense
    with pytest.raises(ValueError, match = 'feed_forward'):
        block(feed_forward = Dense)


@pytest.mark.parametrize('units', [8, 1, 64])
def test_ac09_units_with_a_feed_forward_layer_is_an_error(units):
    """AC-09 / section 9: feed_forward given together with units other than None raises ValueError naming units, at construction."""
    with pytest.raises(ValueError, match = 'units'):
        block(feed_forward = moe(2), units = units)


@pytest.mark.parametrize('activation', ['relu', 'tanh', 'silu'])
def test_ac09_activation_with_a_feed_forward_layer_is_an_error(activation):
    """AC-09 / section 9: feed_forward given together with an activation other than 'gelu' raises ValueError naming activation, at construction."""
    with pytest.raises(ValueError, match = 'activation'):
        block(feed_forward = moe(2), activation = activation)


def test_ac09_the_defaults_given_explicitly_are_accepted_with_a_feed_forward_layer():
    """AC-09 (control): feed_forward together with units = None and activation = 'gelu' (the defaults) constructs; feed_forward = None keeps the default network; units and activation without feed_forward are still accepted."""
    block(feed_forward = moe(2), units = None, activation = 'gelu')
    block(feed_forward = None, units = 8, activation = 'relu')
    block()


# ------------------------------------------------------------------ TransformerBlock, when built

def build(layer, shape = (T, D)):
    layer.name = 'lyr'
    layer.build(shape)
    return layer


def test_ac09_a_feed_forward_layer_with_another_output_shape_is_rejected_at_build():
    """AC-09 / section 9: a feed_forward layer whose output_shape differs from the block's input shape (a test-local layer with one more feature, and Dense(D + 1)) raises ValueError naming feed_forward when the block is built, not at construction."""
    from ztlearn.dl.layers import Dense
    common.setup('numpy', 'manual', 'float64')
    for given in (WiderOutput(), Dense(D + 1)):
        blk = block(feed_forward = given)
        with pytest.raises(ValueError, match = 'feed_forward'):
            build(blk)


def test_ac09_a_matching_feed_forward_layer_is_accepted_at_build():
    """AC-09 (control): a layer with output_shape equal to the block's input shape (Dense(D)) builds without error."""
    from ztlearn.dl.layers import Dense
    common.setup('numpy', 'manual', 'float64')
    build(block(feed_forward = Dense(D)))


def test_ac09_a_layer_that_is_already_a_sublayer_of_another_layer_is_rejected_with_the_build_sublayer_message():
    """AC-09 / section 9: giving the same layer instance to a second block (the layer is already a sublayer of the first one) raises ValueError with the existing message 'already a sublayer'."""
    common.setup('numpy', 'manual', 'float64')
    shared = moe(2, top_k = 1)
    build(block(feed_forward = shared))
    other = block(feed_forward = shared)
    with pytest.raises(ValueError, match = 'already a sublayer'):
        build(other)


def test_ac09_a_layer_with_an_activation_shorthand_is_rejected_with_the_build_sublayer_message():
    """AC-09 / section 9: Dense(D, activation = 'relu') as feed_forward raises ValueError at build with the existing build_sublayer message (it names the activation)."""
    from ztlearn.dl.layers import Dense
    common.setup('numpy', 'manual', 'float64')
    with pytest.raises(ValueError, match = 'activation'):
        build(block(feed_forward = Dense(D, activation = 'relu')))


def test_ac09_a_failed_build_leaves_the_block_without_parameters_and_sublayers():
    """AC-09 / existing build contract: after a build that raised because of the output shape of the given layer, the block has no parameters and no sublayers (nothing stays registered)."""
    common.setup('numpy', 'manual', 'float64')
    broken = block(feed_forward = WiderOutput())
    with pytest.raises(ValueError):
        build(broken)
    assert broken.parameters() == []
    assert broken.sublayers() == []
