# -*- coding: utf-8 -*-
"""FEAT-003 AC-01: the activation registry."""

import inspect

import pytest

import f3common as common


def registry():
    from ztlearn.activations import ActivationFunction
    return ActivationFunction._functions


def test_ac01_new_names_are_in_the_registry_with_their_classes():
    """AC-01: gelu, silu and swish are in ActivationFunction._functions; the classes are GELU and SiLU; swish is SiLU."""
    from ztlearn import activations
    r = registry()
    for name in common.NEW_ACTS:
        assert name in r, name
    assert r['gelu'] is activations.GELU and r['gelu'].__name__ == 'GELU'
    assert r['silu'] is activations.SiLU and r['silu'].__name__ == 'SiLU'
    assert r['swish'] is r['silu']


def test_ac01_the_eleven_earlier_names_keep_their_classes():
    """AC-01: the 11 earlier names are still in the registry, with the classes they had."""
    r = registry()
    for name, cls_name in common.OLD_ACTS.items():
        assert name in r, name
        assert r[name].__name__ == cls_name, (name, r[name])
    assert set(r) == set(common.OLD_ACTS) | set(common.NEW_ACTS)


@pytest.mark.parametrize('name', common.NEW_ACTS)
def test_ac01_is_elementwise_and_no_backward_or_derivative_from_output(name):
    """AC-01: is_elementwise is true for the three names; the classes define neither backward nor derivative_from_output."""
    from ztlearn.activations import ActivationFunction
    act = ActivationFunction(name)
    assert act.is_elementwise is True
    cls = registry()[name]
    assert not hasattr(cls, 'backward')
    assert not hasattr(cls, 'derivative_from_output')


@pytest.mark.parametrize('name', common.NEW_ACTS)
def test_ac01_classes_follow_the_existing_pattern(name):
    """AC-01 / section 4: __init__(self, activation_dict), activation(input_signal), derivative(input_signal), activation_name."""
    cls = registry()[name]
    assert list(inspect.signature(cls.__init__).parameters) == ['self', 'activation_dict']
    assert list(inspect.signature(cls.activation).parameters) == ['self', 'input_signal']
    assert list(inspect.signature(cls.derivative).parameters) == ['self', 'input_signal']
    assert cls({}).activation_name == cls.__name__


def test_ac01_names_of_the_activation_objects():
    """Section 4: ActivationFunction('gelu').name is 'GELU'; 'silu' and 'swish' both give 'SiLU'."""
    from ztlearn.activations import ActivationFunction
    assert ActivationFunction('gelu').name == 'GELU'
    assert ActivationFunction('silu').name == 'SiLU'
    assert ActivationFunction('swish').name == 'SiLU'


def test_ac01_unknown_name_still_raises_and_the_message_lists_the_new_names():
    """Section 9: an unknown activation name raises as before (Exception) and the message lists gelu, silu and swish and the old names."""
    from ztlearn.activations import ActivationFunction
    with pytest.raises(Exception) as info:
        ActivationFunction('no_such_activation')
    text = str(info.value)
    for name in common.NEW_ACTS + list(common.OLD_ACTS):
        assert name in text, name


@pytest.mark.parametrize('name', common.NEW_ACTS)
def test_ac01_names_are_accepted_by_the_activation_layer(name):
    """FR-01: Activation(name) builds for each of the three names, with the activation name kept."""
    from ztlearn.dl.layers import Activation
    layer = Activation(name)
    assert layer.activation_name == name
