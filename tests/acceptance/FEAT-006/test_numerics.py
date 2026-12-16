# -*- coding: utf-8 -*-
"""FEAT-006 AC-11: numerical safety (finite, warning-free outputs and gradients for inputs scaled by 1000 and for T = 1, in both modes
on both backends) and float type (float32 in, float32 out; parameters, outputs and gradients follow floatx), for all four layers."""

import warnings

import numpy as np
import pytest

import f6common as common

D = 4


def all_finite(*arrays):
    return all(np.all(np.isfinite(a)) for a in arrays if a is not None)


def run_quiet(kind, backend_name, mode, dtype, x, r):
    """ forward and gradients with every warning turned into an error: (output, dx, parameter gradients, layer) """
    common.setup(backend_name, mode, dtype)
    layer = common.make_layer(kind, D, built_len = 6, seed = 23, max_length = 6 if kind == 'pemb' else None) if kind == 'pemb' \
        else common.make_layer(kind, D, built_len = 6, seed = 23)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        out, dx, pg = common.pass_for(mode, layer, x, r, backend_name)
        layer.forward(common.as_input(x), True)
    return out, dx, pg, layer


@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac11_inputs_scaled_by_1000_give_finite_warning_free_results(kind, backend_name, mode, dtype):
    """AC-11: inputs scaled by 1000 give finite outputs, input gradient and parameter gradients with every warning turned into an error, in both modes on both backends and both float types."""
    common.need(backend_name)
    x = common.gaussian((2, 5, D), 87, 1000.0)
    r = common.gaussian((2, 5, D), 88)
    out, dx, pg, layer = run_quiet(kind, backend_name, mode, dtype, x, r)
    assert out.shape == dx.shape == x.shape
    assert all_finite(out, dx, *pg.values())
    assert len(pg) == len(layer.parameters())


@pytest.mark.parametrize('kind', ['ff', 'block', 'rms', 'causal'])
def test_ac11_the_scaled_float64_block_output_equals_the_reference(kind):
    """AC-11: on numpy float64, inputs scaled by 1000 give the reference output (composition for the block, loop reference for the feed-forward network) within 1e-9 relative to the largest output value."""
    x = common.gaussian((2, 5, D), 87, 1000.0)
    out, _, _, layer = run_quiet(kind, 'numpy', 'manual', 'float64', x, common.gaussian((2, 5, D), 88))
    p = common.param_arrays(layer)
    if kind == 'ff':
        ref = common.ff_ref(x, p)
    else:
        ref = common.composition(p, x, 2, kind == 'causal', 'rms' if kind == 'rms' else 'layer', 'gelu')
    scale = max(1.0, float(np.max(np.abs(ref))))
    assert np.max(np.abs(out - ref)) <= 1e-9 * scale


@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac11_a_sequence_of_length_one_gives_finite_warning_free_results(kind, backend_name, mode, dtype):
    """AC-11: T = 1 gives finite warning-free outputs and gradients in both modes on both backends and both float types (the softmax of one score: the attention weights of the block are exactly 1)."""
    common.need(backend_name)
    x = common.gaussian((3, 1, D), 91)
    r = common.gaussian((3, 1, D), 92)
    out, dx, pg, layer = run_quiet(kind, backend_name, mode, dtype, x, r)
    assert out.shape == dx.shape == (3, 1, D)
    assert all_finite(out, dx, *pg.values())
    if kind in ('block', 'rms', 'causal'):
        w = common.to_np(layer.attention_weights)
        assert w.shape == (3, 2, 1, 1) and np.all(w == 1.0)


@pytest.mark.parametrize('kind', ['block', 'rms', 'causal', 'ff'])
def test_ac11_zero_input_and_identical_tokens_are_finite(kind):
    """AC-11 / section 8: all-zero input (a layer norm of constant rows, 0 / 0 guarded by eps) and identical tokens scaled by 1000 give finite warning-free results."""
    zero = np.zeros((2, 4, D))
    out, dx, pg, _ = run_quiet(kind, 'numpy', 'manual', 'float64', zero, common.gaussian((2, 4, D), 3))
    assert all_finite(out, dx, *pg.values())
    same = np.tile(common.gaussian((1, 1, D), 4, 1e3), (2, 4, 1))
    out, dx, pg, _ = run_quiet(kind, 'numpy', 'manual', 'float64', same, common.gaussian((2, 4, D), 3))
    assert all_finite(out, dx, *pg.values())


# ------------------------------------------------------------------ float type

@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac11_parameters_outputs_and_gradients_follow_floatx(kind, backend_name, mode, dtype):
    """AC-11: under floatx float32 the parameters, the output, the input gradient and every parameter gradient are float32 (float64 under float64; block.attention_weights too), for all four layers, in both modes on both backends."""
    common.need(backend_name)
    x = common.gaussian((2, 5, D), 95)
    r = common.gaussian((2, 5, D), 96)
    out, dx, pg, layer = run_quiet(kind, backend_name, mode, dtype, x, r)
    assert {common.dtype_name(p.value) for p in layer.parameters()} <= {dtype}
    assert out.dtype.name == dtype and dx.dtype.name == dtype
    assert {g.dtype.name for g in pg.values()} <= {dtype} and len(pg) == len(layer.parameters())
    if kind in ('block', 'rms', 'causal'):
        assert common.dtype_name(layer.attention_weights) == dtype


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('kind', [k for k in common.KINDS if k != 'penc'])
def test_ac11_engine_parameter_gradients_follow_floatx(kind, backend_name, mode):
    """AC-11: the parameter gradients from the engine of each mode, for a model with the layer, are float32 under float32."""
    common.need(backend_name)
    common.setup(backend_name, mode, 'float32')
    layer = common.construct(kind)
    model = common.one_layer_model(layer, (5, D))
    common.seed_layer(layer, 3)
    _, grads = common.engine_grads(model, common.gaussian((3, 5, D), 1), common.gaussian((3, 5, D), 2), objective = common.DotObjective())
    assert grads and {g.dtype.name for g in grads.values()} == {'float32'}
    assert {common.dtype_name(p.value) for p in model.parameters()} == {'float32'}


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac11_float32_input_gives_float32_output_in_a_sequential(backend_name):
    """AC-11: Embedding, PositionalEncoding, TransformerBlock, Dense in a Sequential under float32: predict returns float32 and every parameter is float32."""
    common.need(backend_name)
    common.setup(backend_name, 'manual', 'float32')
    model = common.lm_model('penc', blocks = 1)
    x, _ = common.reverse_data(4, 3)
    assert common.dtype_name(model.predict(x)) == 'float32'
    assert {common.dtype_name(p.value) for p in model.parameters()} == {'float32'}
