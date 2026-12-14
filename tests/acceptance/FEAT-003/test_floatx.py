# -*- coding: utf-8 -*-
"""FEAT-003 AC-11: float type. Under floatx float32 parameters, forward results and gradients of both layers and both activations
are float32; under float64 they are float64."""

import numpy as np
import pytest

import f3common as common


@pytest.mark.parametrize('floatx', common.DTYPES)
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac11_layers_keep_the_float_type(kind, backend_name, mode, floatx):
    """AC-11: parameters, forward output and parameter gradients (engine of the mode) have the dtype of floatx(); in manual mode so does the input gradient."""
    common.need(backend_name)
    common.setup(backend_name, mode, floatx)
    shape = (3, 4, 6)
    layer = common.layer_class(kind)()
    model = common.one_layer_model(layer, shape[1:])
    for p in model.parameters():
        assert common.dtype_name(p.value) == floatx, p.name
    x = common.gaussian(shape, 91)
    r = common.gaussian(shape, 92)
    out = model.forward(common.as_input(x), True)
    assert common.dtype_name(out) == floatx
    loss, grads = common.engine_grads(model, x, r)
    assert grads and all(g.dtype.name == floatx for g in grads.values()), {n: g.dtype.name for n, g in grads.items()}
    for p in model.parameters():
        assert common.dtype_name(p.value) == floatx
    if mode == 'manual':
        _, dx, pg = common.manual_layer_pass(layer, x, r)
        assert dx.dtype.name == floatx and all(g.dtype.name == floatx for g in pg.values())


@pytest.mark.parametrize('floatx', common.DTYPES)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac11_layers_keep_the_dtype_of_a_float_input(kind, backend_name, floatx):
    """AC-11 / section 3: a layer built under floatx gives output of the input's dtype for an input of the same dtype on both backends, 2-D, 3-D and 4-D."""
    common.need(backend_name)
    common.setup(backend_name, 'manual', floatx)
    for rank in (2, 3, 4):
        shape = common.shape_for_rank(rank, 5)
        layer = common.make_layer(kind, shape[1:])
        out = layer.forward(common.as_input(common.gaussian(shape, 93)), False)
        assert common.dtype_name(out) == floatx and common.to_np(out).shape == shape


@pytest.mark.parametrize('input_dtype', common.DTYPES)
@pytest.mark.parametrize('floatx', common.DTYPES)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('name', common.NEW_ACTS)
def test_ac11_activations_keep_the_float_type(name, backend_name, floatx, input_dtype):
    """AC-11 / section 3: forward and backward of gelu, silu and swish return the dtype of their float32 / float64 inputs under either floatx, on both backends."""
    from ztlearn.activations import ActivationFunction
    common.need(backend_name)
    common.setup(backend_name, 'manual', floatx)
    x = np.random.RandomState(4).uniform(0.1, 0.9, (5, 4)).astype(input_dtype)
    g = np.random.RandomState(5).uniform(0.1, 0.9, (5, 4)).astype(input_dtype)
    act = ActivationFunction(name)
    assert common.dtype_name(act.forward(common.given(x))) == input_dtype
    assert common.dtype_name(act.backward(common.given(x), common.given(g))) == input_dtype
    assert common.dtype_name(act.activation_func.derivative(common.given(x))) == input_dtype
