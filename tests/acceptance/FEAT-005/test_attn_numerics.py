# -*- coding: utf-8 -*-
"""FEAT-005 AC-11: numerical safety (finite, warning-free outputs and gradients for inputs scaled by 1000 and for T = 1, in both
modes) and float type (float32 in, float32 out; parameters, outputs, gradients and attention_weights follow floatx)."""

import warnings

import numpy as np
import pytest

import f5common as common

D = 4


def all_finite(*arrays):
    return all(np.all(np.isfinite(a)) for a in arrays)


def run_quiet(kind, causal, backend_name, mode, dtype, x, r, heads = 2):
    """ forward and gradients with every warning turned into an error: (output, dx, parameter gradients, attention weights, layer) """
    common.setup(backend_name, mode, dtype)
    layer = common.make_layer(kind, D, built_len = 6, heads = heads, causal = causal, seed = 23)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        out, dx, pg = common.pass_for(mode, layer, x, r, backend_name)
        layer.forward(common.as_input(x), True)
    return out, dx, pg, common.to_np(layer.attention_weights), layer


@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('causal', [False, True], ids = ['full', 'causal'])
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac11_inputs_scaled_by_1000_give_finite_warning_free_results(kind, backend_name, mode, causal, dtype):
    """AC-11: inputs scaled by 1000 (scores around 1e6) give finite outputs, input gradient, parameter gradients and attention weights, with every warning turned into an error, in both modes on both backends and both float types; the attention weights are non-negative, rows sum to 1 (within 1e-5) and, where a row has several allowed positions, are close to one-hot (largest weight at least 0.99)."""
    common.need(backend_name)
    x = common.gaussian((2, 5, D), 87, 1000.0)
    r = common.gaussian((2, 5, D), 88)
    out, dx, pg, w, layer = run_quiet(kind, causal, backend_name, mode, dtype, x, r)
    assert all_finite(out, dx, w, *pg.values())
    assert np.all(w >= 0) and np.allclose(w.sum(axis = -1).astype(np.float64), 1.0, atol = 1e-5, rtol = 0)
    ref = common.ref_for(layer, kind, 2, causal).forward(x.astype(dtype).astype(np.float64))[1]
    assert ref.max(axis = -1).min() >= 0.99, 'premise: the reference weights are nearly one-hot'
    assert w.max(axis = -1).min() >= 0.99
    if causal:
        t = w.shape[-1]
        assert np.all(w[..., np.triu(np.ones((t, t), dtype = bool), 1)] == 0.0)


@pytest.mark.parametrize('causal', [False, True], ids = ['full', 'causal'])
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac11_the_scaled_float64_output_equals_the_reference(kind, causal):
    """AC-11: on numpy float64, inputs scaled by 1000 give the loop reference output within 1e-9 relative to the largest output value (the weights are a max-shifted softmax)."""
    x = common.gaussian((2, 5, D), 87, 1000.0)
    out, _, _, w, layer = run_quiet(kind, causal, 'numpy', 'manual', 'float64', x, common.gaussian((2, 5, D), 88))
    y_ref, w_ref = common.ref_for(layer, kind, 2, causal).forward(x)
    scale = max(1.0, float(np.max(np.abs(y_ref))))
    assert np.max(np.abs(out - y_ref)) <= 1e-9 * scale
    common.assert_close(w, w_ref, 1e-10, 'weights')


@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('causal', [False, True], ids = ['full', 'causal'])
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac11_a_sequence_of_length_one_gives_finite_warning_free_results(kind, backend_name, mode, causal, dtype):
    """AC-11: T = 1 (the softmax of one score) gives finite warning-free outputs and gradients in both modes on both backends and both float types; the attention weights are exactly 1."""
    common.need(backend_name)
    x = common.gaussian((3, 1, D), 91)
    r = common.gaussian((3, 1, D), 92)
    out, dx, pg, w, _ = run_quiet(kind, causal, backend_name, mode, dtype, x, r)
    assert all_finite(out, dx, *pg.values())
    assert w.shape == ((3, 1, 1) if kind == 'attn' else (3, 2, 1, 1)) and np.all(w == 1.0)
    assert out.shape == dx.shape == (3, 1, D)


@pytest.mark.parametrize('kind', common.KINDS)
def test_ac11_a_row_of_equal_huge_scores_and_zero_input_are_finite(kind):
    """AC-11 / section 8: all-zero input and identical tokens scaled by 1000 give finite warning-free results (equal weights, no 0 / 0)."""
    zero = np.zeros((2, 4, D))
    out, dx, pg, w, _ = run_quiet(kind, True, 'numpy', 'manual', 'float64', zero, common.gaussian((2, 4, D), 3))
    assert all_finite(out, dx, w, *pg.values())
    same = np.tile(common.gaussian((1, 1, D), 4, 1e3), (2, 4, 1))
    out, dx, pg, w, _ = run_quiet(kind, False, 'numpy', 'manual', 'float64', same, common.gaussian((2, 4, D), 3))
    assert all_finite(out, dx, w, *pg.values())
    common.assert_close(w, np.full(w.shape, 0.25), 1e-6, 'equal weights')


# ------------------------------------------------------------------ float type

@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('causal', [False, True], ids = ['full', 'causal'])
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac11_parameters_outputs_gradients_and_attention_weights_follow_floatx(kind, backend_name, mode, causal, dtype):
    """AC-11: under floatx float32 the parameters, the output, the input gradient, every parameter gradient and attention_weights are float32 (float64 under float64), for both layers, causal and not, in both modes on both backends."""
    common.need(backend_name)
    x = common.gaussian((2, 5, D), 95)
    r = common.gaussian((2, 5, D), 96)
    out, dx, pg, w, layer = run_quiet(kind, causal, backend_name, mode, dtype, x, r)
    assert {common.dtype_name(p.value) for p in layer.parameters()} == {dtype}
    assert out.dtype.name == dtype and dx.dtype.name == dtype and w.dtype.name == dtype
    assert {g.dtype.name for g in pg.values()} == {dtype} and len(pg) == len(layer.parameters())


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac11_engine_parameter_gradients_follow_floatx(kind, backend_name, mode):
    """AC-11: the parameter gradients from the engine of each mode, for a model with the layer, are float32 under float32."""
    common.need(backend_name)
    common.setup(backend_name, mode, 'float32')
    layer = common.make_layer(kind, D, heads = 2, causal = True)
    model = common.one_layer_model(layer, (5, D))
    common.seed_layer(layer, 3)
    _, grads = common.engine_grads(model, common.gaussian((3, 5, D), 1), common.gaussian((3, 5, D), 2), objective = common.DotObjective())
    assert grads and {g.dtype.name for g in grads.values()} == {'float32'}
    assert {common.dtype_name(p.value) for p in model.parameters()} == {'float32'}
