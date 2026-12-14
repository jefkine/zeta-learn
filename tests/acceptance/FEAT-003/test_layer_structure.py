# -*- coding: utf-8 -*-
"""FEAT-003 AC-06: layer structure (export, signature, parameters, shapes, names, dtype, rebuild, eps errors)."""

import inspect

import numpy as np
import pytest

import f3common as common

KINDS = common.KINDS


@pytest.mark.parametrize('kind', KINDS)
def test_ac06_exported_from_the_layers_package_and_a_layer_subclass(kind):
    """AC-06: LayerNormalization and RMSNorm are exported from ztlearn.dl.layers (and defined in layers/normalization.py) and are Layer subclasses."""
    from ztlearn.dl import layers
    cls = common.layer_class(kind)
    assert getattr(layers, common.CLASS_NAME[kind]) is cls
    assert issubclass(cls, layers.Layer) and cls is not layers.Layer
    assert cls.__module__ == 'ztlearn.dl.layers.normalization'
    assert 'backward' in cls.__dict__, 'the layer must define its own backward'
    from ztlearn.dl.layers import normalization
    assert getattr(normalization, common.CLASS_NAME[kind]) is cls


def test_ac06_layer_normalization_1d_is_kept_and_is_a_different_class():
    """FR-08: LayerNormalization1D is still exported and is not the new class."""
    from ztlearn.dl import layers
    assert layers.LayerNormalization1D is not layers.LayerNormalization


@pytest.mark.parametrize('kind', KINDS)
def test_ac06_constructor_defaults(kind):
    """AC-06: the constructor has the argument eps with the default of section 4 (1e-5 for LayerNormalization, 1e-6 for RMSNorm) and no other option (input_shape is the only other argument allowed, as for other layers)."""
    params = inspect.signature(common.layer_class(kind)).parameters
    assert 'eps' in params and params['eps'].default == common.DEFAULT_EPS[kind]
    assert set(params) <= {'eps', 'input_shape'}, list(params)
    common.layer_class(kind)()   # constructible without arguments


@pytest.mark.parametrize('floatx', common.DTYPES)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('shape', [(8,), (5, 8), (2, 5, 8)], ids = ['1d', '2d', '3d'])
@pytest.mark.parametrize('kind', KINDS)
def test_ac06_parameters_names_shapes_values_and_dtype(kind, shape, backend_name, floatx):
    """AC-06: for input shapes (8,), (5, 8), (2, 5, 8): the parameters are <name>/gamma (and <name>/beta for LayerNormalization) of shape (8,), starting at 1 and 0, in B.floatx(); output_shape equals input_shape; RMSNorm has exactly one parameter; buffers() is empty."""
    common.setup(backend_name, 'manual', floatx)
    layer = common.make_layer(kind, shape, name = 'unit_x')
    params = layer.parameters()
    expected = ['unit_x/gamma'] + (['unit_x/beta'] if kind == 'ln' else [])
    assert [p.name for p in params] == expected
    assert len(params) == (2 if kind == 'ln' else 1)
    for p in params:
        assert tuple(p.value.shape) == (8,)
        assert common.dtype_name(p.value) == floatx
        assert p.trainable is True
    assert np.array_equal(common.to_np(layer.gamma.value), np.ones(8))
    if kind == 'ln':
        assert np.array_equal(common.to_np(layer.beta.value), np.zeros(8))
    else:
        assert not hasattr(layer, 'beta')
    assert tuple(layer.output_shape) == shape
    assert tuple(layer.input_shape) == shape
    assert layer.buffers() == {}


@pytest.mark.parametrize('kind', KINDS)
def test_ac06_default_names_in_a_model(kind):
    """AC-06 / section 4: inside a Sequential the parameters are named layernormalization_1/gamma, layernormalization_1/beta and rmsnorm_1/gamma."""
    common.setup('numpy', 'manual', 'float32')
    model = common.one_layer_model(common.layer_class(kind)(), (4, 6))
    expected = {'ln': ['layernormalization_1/gamma', 'layernormalization_1/beta'], 'rms': ['rmsnorm_1/gamma']}[kind]
    assert [p.name for p in model.parameters()] == expected


@pytest.mark.parametrize('kind', KINDS)
def test_ac06_rebuild_with_another_feature_size_gives_the_new_shapes(kind):
    """AC-06 / section 8: the same layer object rebuilt with another feature size has parameters of the new shape, with the starting values, and no stale parameter."""
    common.setup('numpy', 'manual', 'float32')
    layer = common.make_layer(kind, (5, 8), name = 'unit_x')
    common.set_params(layer, np.full(8, 3.0), np.full(8, 2.0) if kind == 'ln' else None)
    layer.build((2, 5, 6))
    params = layer.parameters()
    assert len(params) == (2 if kind == 'ln' else 1)
    assert all(tuple(p.value.shape) == (6,) for p in params)
    assert np.array_equal(common.to_np(layer.gamma.value), np.ones(6))
    if kind == 'ln':
        assert np.array_equal(common.to_np(layer.beta.value), np.zeros(6))
    assert tuple(layer.output_shape) == (2, 5, 6)
    out = layer.forward(common.as_input(np.random.RandomState(1).randn(3, 5, 6)), False)
    assert common.to_np(out).shape == (3, 5, 6)


@pytest.mark.parametrize('bad', [0, 0.0, -1e-5, -1, 'a', '1e-5', None, True, False, [1e-5], float('nan')],
                         ids = ['zero-int', 'zero', 'negative-float', 'negative-int', 'str', 'numeric-str', 'none', 'true', 'false', 'list', 'nan'])
@pytest.mark.parametrize('kind', KINDS)
def test_ac06_eps_that_is_not_a_number_above_zero_raises_value_error(kind, bad):
    """AC-06 / section 9: eps of 0, a negative number, a non-number, a bool or NaN raises ValueError in the constructor."""
    with pytest.raises(ValueError):
        common.layer_class(kind)(eps = bad)


@pytest.mark.parametrize('good', [1e-5, 1e-12, 0.5, 1, 3], ids = ['1e-5', '1e-12', '0.5', 'int-1', 'int-3'])
@pytest.mark.parametrize('kind', KINDS)
def test_ac06_positive_numbers_are_accepted_as_eps(kind, good):
    """AC-06 / section 9: any number above 0 (a float or an int) is accepted and the layer builds."""
    common.setup('numpy', 'manual', 'float64')
    layer = common.layer_class(kind)(eps = good)
    layer.build((4,))
    assert tuple(layer.output_shape) == (4,)
