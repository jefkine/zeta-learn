# -*- coding: utf-8 -*-
"""FEAT-005 AC-07 (hand-written backward, float64: closed form of section 4 and central differences, frozen layer) and AC-10 (sequence
length: layers built for 6 positions run on 1, 3 and 9)."""

import numpy as np
import pytest

import f5common as common

CONFIGS = {
    'attn-D3'       : ('attn', dict(d_model = 3)),
    'attn-units2'   : ('attn', dict(d_model = 3, units = 2)),
    'attn-units5'   : ('attn', dict(d_model = 2, units = 5)),
    'mha-h1'        : ('mha',  dict(d_model = 4, heads = 1)),
    'mha-h2'        : ('mha',  dict(d_model = 4, heads = 2)),
    'mha-h4'        : ('mha',  dict(d_model = 4, heads = 4)),
}


def out_dim(kw):
    return kw.get('units') or kw['d_model']


def fd_check(layer, x, r, dx, pg, atol = 1e-6):
    """ dx and every parameter gradient against central differences of sum(forward(x) * r) """
    f = lambda v: float(np.sum(common.forward_np(layer, v) * r))
    common.assert_close(dx, common.fd_grad(f, x), atol, 'dx vs finite differences')
    for p in layer.parameters():
        original = common.to_np(p.value)

        def probe(v, p = p):
            p.value[...] = v
            return f(x)

        num = common.fd_grad(probe, original)
        p.value[...] = original
        common.assert_close(pg[common.short(p)], num, atol, p.name + ' vs finite differences')


# ------------------------------------------------------------------ AC-07

@pytest.mark.parametrize('causal', [False, True], ids = ['full', 'causal'])
@pytest.mark.parametrize('config', sorted(CONFIGS))
def test_ac07_backward_equals_central_differences(config, causal):
    """AC-07: manual-mode float64 backward of both layers (single and multi-head, units different from D, causal and not): the returned gradient and every parameter gradient of sum(forward(x) * R) agree with central differences within 1e-6."""
    kind, kw = CONFIGS[config]
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer(kind, causal = causal, **kw)
    x = common.gaussian((2, 3, kw['d_model']), 41)
    r = common.gaussian((2, 3, out_dim(kw)), 42)
    _, dx, pg = common.manual_pass(layer, x, r)
    assert sorted(pg) == sorted(common.param_arrays(layer))
    assert all(g is not None for g in pg.values())
    fd_check(layer, x, r, dx, pg)


@pytest.mark.parametrize('causal', [False, True], ids = ['full', 'causal'])
@pytest.mark.parametrize('config', sorted(CONFIGS))
def test_ac07_backward_equals_the_closed_form_of_section_4(config, causal):
    """AC-07: the returned gradient equals the closed form of section 4 computed by the test (dV = A^T g, dA = g V^T, dS = A * (dA - sum(dA * A)), dQ = dS K / sqrt(d), dK = dS^T Q / sqrt(d), summed through the three projections) within 1e-9; the parameter gradients equal the closed forms X^T dQ etc. within 1e-9."""
    kind, kw = CONFIGS[config]
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer(kind, causal = causal, **kw)
    x = common.gaussian((2, 3, kw['d_model']), 41)
    r = common.gaussian((2, 3, out_dim(kw)), 42)
    ref = common.ref_for(layer, kind, kw.get('heads', 1), causal)
    _, dx, pg = common.manual_pass(layer, x, r)
    dx_ref, grads_ref = ref.backward(x, r)
    common.assert_close(dx, dx_ref, 1e-9, 'returned gradient')
    for name, g in grads_ref.items():
        common.assert_close(pg[name], g, 1e-9, name)


@pytest.mark.parametrize('kind', common.KINDS)
def test_ac07_gradients_do_not_accumulate_over_two_backward_passes(kind):
    """AC-07: two forward/backward passes on the same data give the same parameter gradients (backward sets the gradients, it does not add to the old ones)."""
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer(kind, 4, heads = 2)
    x, r = common.gaussian((2, 3, 4), 1), common.gaussian((2, 3, 4), 2)
    _, _, first = common.manual_pass(layer, x, r)
    first = {k: v.copy() for k, v in first.items()}
    layer.forward(common.as_input(x), True)
    layer.backward(common.as_input(r))
    second = common.grad_arrays(layer)
    for k in first:
        common.assert_close(second[k], first[k], 1e-12, k)


@pytest.mark.parametrize('causal', [False, True], ids = ['full', 'causal'])
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac07_frozen_layer_returns_the_input_gradient_and_sets_no_parameter_gradient(kind, causal):
    """AC-07 / section 8: a frozen layer (trainable = False) returns the same input gradient as a trainable one within 1e-12, and no parameter of any sublayer has a gradient; the trainable one has a gradient for every parameter; the flag reaches every sublayer and parameter."""
    common.setup('numpy', 'manual', 'float64')
    live   = common.make_layer(kind, 4, heads = 2, causal = causal, seed = 3)
    frozen = common.make_layer(kind, 4, heads = 2, causal = causal, seed = 3)
    frozen.trainable = False
    assert all(s.trainable is False for s in frozen.sublayers()) and all(p.trainable is False for p in frozen.parameters())
    x, r = common.gaussian((2, 3, 4), 51), common.gaussian((2, 3, 4), 52)
    _, dx_live, pg_live = common.manual_pass(live, x, r)
    _, dx_frozen, pg_frozen = common.manual_pass(frozen, x, r)
    common.assert_close(dx_frozen, dx_live, 1e-12, 'dx')
    assert all(g is None for g in pg_frozen.values()), [k for k, g in pg_frozen.items() if g is not None]
    assert all(g is not None for g in pg_live.values())
    assert not np.allclose(dx_live, 0.0)


# ------------------------------------------------------------------ AC-10

LENGTHS = [1, 3, 9]


@pytest.mark.parametrize('causal', [False, True], ids = ['full', 'causal'])
@pytest.mark.parametrize('length', LENGTHS)
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac10_a_layer_built_for_6_positions_gives_reference_values_on_other_lengths(kind, length, causal):
    """AC-10: a layer built with (6, D) gives the loop-reference output and attention_weights (shape (N, T, T) or (N, h, T, T) of the last pass) for sequences of length 1, 3 and 9, causal and not (float64, within 1e-10)."""
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer(kind, 4, built_len = 6, heads = 2, causal = causal)
    x = common.gaussian((2, length, 4), 61 + length)
    out = common.forward_np(layer, x)
    w   = common.to_np(layer.attention_weights)
    y_ref, w_ref = common.ref_for(layer, kind, 2, causal).forward(x)
    assert out.shape == (2, length, 4)
    assert w.shape == ((2, length, length) if kind == 'attn' else (2, 2, length, length))
    common.assert_close(out, y_ref, 1e-10, 'output')
    common.assert_close(w, w_ref, 1e-10, 'weights')


@pytest.mark.parametrize('causal', [False, True], ids = ['full', 'causal'])
@pytest.mark.parametrize('length', LENGTHS)
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac10_gradients_on_other_lengths_equal_central_differences_and_the_closed_form(kind, length, causal):
    """AC-10: backward of a layer built with (6, D) on sequences of length 1, 3 and 9 (causal and not) returns gradients of the shape of the input that agree with central differences within 1e-6 and with the closed form within 1e-9."""
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer(kind, 4, built_len = 6, heads = 2, causal = causal)
    x = common.gaussian((1, length, 4), 71 + length)
    r = common.gaussian((1, length, 4), 72 + length)
    _, dx, pg = common.manual_pass(layer, x, r)
    assert dx.shape == x.shape
    dx_ref, grads_ref = common.ref_for(layer, kind, 2, causal).backward(x, r)
    common.assert_close(dx, dx_ref, 1e-9, 'dx closed form')
    for name, g in grads_ref.items():
        common.assert_close(pg[name], g, 1e-9, name)
    fd_check(layer, x, r, dx, pg)


@pytest.mark.parametrize('kind', common.KINDS)
def test_ac10_the_same_layer_runs_on_several_lengths_in_a_row(kind):
    """AC-10: forward and backward of one layer on lengths 9, 1, 6, 3 in a row each give the shapes of the pass at hand."""
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer(kind, 4, built_len = 6, heads = 2, causal = True)
    for length in (9, 1, 6, 3):
        x = common.gaussian((2, length, 4), length)
        out, dx, pg = common.manual_pass(layer, x, common.gaussian((2, length, 4), 5))
        assert out.shape == dx.shape == x.shape
        assert common.to_np(layer.attention_weights).shape[-2:] == (length, length)


@pytest.mark.parametrize('kind', common.KINDS)
def test_ac10_a_causal_layer_on_a_prefix_gives_the_prefix_of_the_output(kind):
    """AC-10 / FR-04: for a causal layer, the output on the first 3 positions of a sequence equals the first 3 positions of the output on all 7 (within 1e-12)."""
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer(kind, 4, heads = 2, causal = True)
    x = common.gaussian((2, 7, 4), 9)
    full   = common.forward_np(layer, x)
    prefix = common.forward_np(layer, x[:, :3])
    common.assert_close(prefix, full[:, :3], 1e-12, 'prefix')
