# -*- coding: utf-8 -*-
"""FEAT-014 AC-02: CrossAttention forward. The output and attention_weights equal the formula of section 4 computed with numpy from the
layer's own weights (f14common.cross_ref), within 1e-10 (float64) for the cases of section 8 on both backends; float32 within 1e-4 with a
float32 result. The cases cover T = S and T != S, S = 1, T = 1, C = D and C != D (also C not divisible by the number of heads), 1, 2, 3 and
4 heads, batch 1 and more, and passes with other lengths than at build."""

import numpy as np
import pytest

import f14common as common


def run_case(backend_name, case_id, floatx, as_tuple = False):
    common.setup(backend_name, 'manual', floatx)
    case  = common.CROSS_CASES[case_id]
    layer = common.make_cross(case)
    x, c  = common.inputs_for(case)
    xs, cs = common.arr(x), common.arr(c)
    out   = layer.forward((xs, cs) if as_tuple else [xs, cs], False)
    p     = common.param_arrays(layer)
    want, weights = common.cross_ref(common.to_np(xs).astype(np.float64), common.to_np(cs).astype(np.float64), p, case['heads'])
    return case, layer, out, want, weights


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('case_id', common.CROSS_IDS)
def test_ac02_output_and_weights_equal_the_numpy_formula_in_float64(backend_name, case_id):
    """AC-02: forward([x, context]) equals y = output(join(softmax(Q K^T / sqrt(d)) V)) with Q from x and K, V from the context, and
    attention_weights equals the softmax A (N, h, T, S), within 1e-10 (float64), on numpy and torch."""
    case, layer, out, want, weights = run_case(backend_name, case_id, 'float64')
    assert tuple(out.shape) == (case['n'], case['t'], case['d'])
    common.assert_close(out, want, 1e-10, 'output')
    assert tuple(layer.attention_weights.shape) == (case['n'], case['heads'], case['t'], case['s'])
    common.assert_close(layer.attention_weights, weights, 1e-10, 'attention_weights')
    np.testing.assert_allclose(common.to_np(layer.attention_weights).sum(axis = -1), 1.0, atol = 1e-12)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('case_id', common.CROSS_IDS)
def test_ac02_float32_within_1e_4_and_the_result_is_float32(backend_name, case_id):
    """AC-02: in float32 the output and the attention weights are float32 and equal the formula (computed in float64 from the same float32
    weights and inputs) within 1e-4."""
    case, layer, out, want, weights = run_case(backend_name, case_id, 'float32')
    assert common.dtype_name(out) == 'float32' and common.dtype_name(layer.attention_weights) == 'float32'
    common.assert_close(out, want, 1e-4, 'output')
    common.assert_close(layer.attention_weights, weights, 1e-4, 'attention_weights')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_a_tuple_is_accepted_like_a_list(backend_name):
    """AC-02 / section 4: inputs may be a list or a tuple of exactly two arrays; both give the same result."""
    _, _, as_tuple, want, _ = run_case(backend_name, 'h2_spec', 'float64', as_tuple = True)
    _, _, as_list, _, _ = run_case(backend_name, 'h2_spec', 'float64')
    common.assert_close(as_tuple, want, 1e-10, 'tuple')
    common.assert_close(as_list, common.to_np(as_tuple), 0.0, 'list vs tuple')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_training_flag_does_not_change_the_result(backend_name):
    """AC-02: CrossAttention has no dropout: forward with training True and False gives the same output."""
    common.setup(backend_name, 'manual', 'float64')
    case  = common.CROSS_CASES['h2_spec']
    layer = common.make_cross(case)
    x, c  = common.inputs_for(case)
    a = common.to_np(layer.forward(common.pair(x, c), True))
    b = common.to_np(layer.forward(common.pair(x, c), False))
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_one_layer_takes_passes_of_different_lengths(backend_name):
    """AC-02 / section 4: a layer built for (5, 7) takes passes with T = 5, 2, 1 and 9 and S = 7, 11, 1 and 3 in turn (D and C fixed), each
    equal to the formula; the attention weights follow the lengths of the last pass."""
    common.setup(backend_name, 'manual', 'float64')
    case  = common.CROSS_CASES['h2_spec']
    layer = common.make_cross(case)
    p     = common.param_arrays(layer)
    for t, s in ((5, 7), (2, 11), (1, 1), (9, 3), (5, 7)):
        x = common.formula_input((3, t, case['d']), 0.1 * t, 1.1)
        c = common.formula_input((3, s, case['c']), 0.2 * s, 0.9)
        out = layer.forward(common.pair(x, c), False)
        want, weights = common.cross_ref(x, c, p, case['heads'])
        common.assert_close(out, want, 1e-10, 'output T={} S={}'.format(t, s))
        common.assert_close(layer.attention_weights, weights, 1e-10, 'weights T={} S={}'.format(t, s))


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_queries_come_from_x_and_keys_and_values_from_the_context(backend_name):
    """AC-02 / section 4 (the roles): changing one context position changes the output at every position (every position sees the whole
    context); changing x at one position changes the output at that position only (no mask, and the keys and values do not depend on x)."""
    common.setup(backend_name, 'manual', 'float64')
    case  = common.CROSS_CASES['h2_t_eq_s']
    layer = common.make_cross(case)
    x, c  = common.inputs_for(case)
    base  = common.forward_np(layer, x, c)
    c2    = c.copy()
    c2[:, 2, :] += 0.5
    changed = common.forward_np(layer, x, c2)
    assert np.all(np.max(np.abs(changed - base), axis = (0, 2)) > 1e-6), 'every position must see every context position'
    x2 = x.copy()
    x2[:, 3, :] += 0.5
    moved = common.forward_np(layer, x2, c)
    diff  = np.max(np.abs(moved - base), axis = (0, 2))
    assert diff[3] > 1e-6 and np.all(np.delete(diff, 3) <= 1e-12), diff


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_attention_weights_are_a_copy_that_later_passes_do_not_change(backend_name):
    """AC-02 / section 4: attention_weights is an untraced copy: the array kept after one pass is not changed by the next pass."""
    common.setup(backend_name, 'manual', 'float64')
    case  = common.CROSS_CASES['h2_spec']
    layer = common.make_cross(case)
    x, c  = common.inputs_for(case)
    layer.forward(common.pair(x, c), False)
    first = layer.attention_weights
    kept  = common.to_np(first)
    layer.forward(common.pair(x * 0.3 + 0.1, c[:, ::-1].copy()), False)
    np.testing.assert_array_equal(common.to_np(first), kept)
    assert common.is_plain(layer.attention_weights)
