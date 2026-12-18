# -*- coding: utf-8 -*-
"""FEAT-014 AC-03: CrossAttention gradients. In manual mode the returned [grad_x, grad_context] and every parameter gradient agree with
central finite differences of the scalar sum(output * r) (float64, relative 1e-6 on the scale of the array, see f14common.assert_rel) on
both backends; the auto mode (numpy tape, torch.autograd) and torch give the same gradients as numpy manual within 1e-9. The sublayer
gradients follow the rule of section 4: grad_x is what query.backward returns, grad_context is the sum of what key.backward and
value.backward return."""

import numpy as np
import pytest

import f14common as common

FD_CASES = ['h1_equal', 'h2_other_len', 'h4_s1', 'h2_t1', 'h3_batch1', 'h4_c_gt_d']


def reference(case_id):
    """ numpy manual float64 pass of a case: (case, x, c, r, result) """
    common.setup('numpy', 'manual', 'float64')
    case  = common.CROSS_CASES[case_id]
    layer = common.make_cross(case)
    x, c  = common.inputs_for(case)
    r     = common.upstream_for(case)
    return case, x, c, r, common.manual_pass(layer, x, c, r)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('case_id', FD_CASES)
def test_ac03_manual_gradients_agree_with_finite_differences(backend_name, case_id):
    """AC-03: in manual mode grad_x, grad_context and the eight parameter gradients equal central finite differences of sum(output * r)
    (float64, relative 1e-6), on numpy and torch; backward returns two arrays shaped like x and the context."""
    common.setup(backend_name, 'manual', 'float64')
    case  = common.CROSS_CASES[case_id]
    layer = common.make_cross(case)
    x, c  = common.inputs_for(case)
    r     = common.upstream_for(case)
    out, gx, gc, pg = common.manual_pass(layer, x, c, r)
    assert gx.shape == x.shape and gc.shape == c.shape
    assert sorted(pg) == sorted(['query/weights', 'query/bias', 'key/weights', 'key/bias', 'value/weights', 'value/bias', 'output/weights', 'output/bias'])
    assert all(g is not None and np.all(np.isfinite(g)) for g in pg.values())
    common.fd_check(layer, x, c, r, gx, gc, pg, 1e-6, label = case_id)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac03_backward_returns_a_list_of_two_arrays_of_the_input_shapes(backend_name):
    """AC-03 / section 4: backward(grad) returns the list [grad_x, grad_context] (a list), with the shapes of x (N, T, D) and of the context
    (N, S, C), in the active float type; the parameter gradients have that type too."""
    common.setup(backend_name, 'manual', 'float32')
    case  = common.CROSS_CASES['h2_spec']
    layer = common.make_cross(case)
    x, c  = common.inputs_for(case)
    layer.forward(common.pair(x, c), True)
    res = layer.backward(common.arr(common.upstream_for(case)))
    assert type(res) is list and len(res) == 2
    assert tuple(res[0].shape) == x.shape and tuple(res[1].shape) == c.shape
    assert common.dtype_name(res[0]) == 'float32' and common.dtype_name(res[1]) == 'float32'
    assert all(common.dtype_name(p.grad) == 'float32' for p in layer.parameters())


@pytest.mark.parametrize('config', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('case_id', ['h2_spec', 'h2_other_len', 'h4_s1', 'h3_batch1', 'h4_c_gt_d'])
def test_ac03_every_mode_and_backend_gives_the_numpy_manual_gradients(config, case_id):
    """AC-03: grad_x, grad_context, the output and every parameter gradient of numpy-auto, torch-manual and torch-auto equal those of
    numpy-manual (same weights by name) within 1e-9 (float64)."""
    backend_name, mode = config
    case, x, c, r, ref = reference(case_id)
    common.setup(backend_name, mode, 'float64')
    other = common.make_cross(case)
    out, gx, gc, pg = common.pass_for(mode, other, x, c, r, backend_name)
    common.assert_close(out, ref[0], 1e-9, 'output')
    common.assert_close(gx, ref[1], 1e-9, 'grad_x')
    common.assert_close(gc, ref[2], 1e-9, 'grad_context')
    assert sorted(pg) == sorted(ref[3])
    for name, want in ref[3].items():
        assert pg[name] is not None, name
        common.assert_close(pg[name], want, 1e-9, name)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac03_context_gradient_has_a_key_path_and_a_value_path(backend_name):
    """AC-03 / section 4 (Backward): grad_context is the sum of the context gradients of the key and value sublayers. With the key weights
    zeroed (the scores no longer depend on the context) only the value path remains: grad_context is then not zero and agrees with finite
    differences. With every weight seeded both paths act and the whole grad_context agrees with finite differences (the main test of this
    file), which a missing key path or a missing value path would break."""
    common.setup(backend_name, 'manual', 'float64')
    case  = common.CROSS_CASES['h2_spec']
    x, c  = common.inputs_for(case)
    r     = common.upstream_for(case)
    layer = common.make_cross(case)
    for p in layer.parameters():
        if '/key/weights' in p.name:
            p.value[...] = common.arr(np.zeros(tuple(p.value.shape)))
    out, gx, gc, pg = common.manual_pass(layer, x, c, r)
    assert np.max(np.abs(gc)) > 1e-6
    common.fd_check(layer, x, c, r, gx, gc, pg, 1e-6, label = 'key weights zeroed')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac03_backward_can_follow_a_second_forward_with_other_lengths(backend_name):
    """AC-03: the arrays kept for backward are those of the last forward pass: forward with (T, S) = (5, 7), then forward with (2, 11), then
    backward gives the gradients of the second pass (finite differences of that pass)."""
    common.setup(backend_name, 'manual', 'float64')
    case  = common.CROSS_CASES['h2_spec']
    layer = common.make_cross(case)
    x1, c1 = common.inputs_for(case)
    layer.forward(common.pair(x1, c1), True)
    x2 = common.formula_input((3, 2, 8), 0.4)
    c2 = common.formula_input((3, 11, 6), 1.4)
    r  = common.formula_input((3, 2, 8), 2.2)
    out, gx, gc, pg = common.manual_pass(layer, x2, c2, r)
    common.fd_check(layer, x2, c2, r, gx, gc, pg, 1e-6, label = 'second pass')
