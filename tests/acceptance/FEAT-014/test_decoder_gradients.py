# -*- coding: utf-8 -*-
"""FEAT-014 AC-05: DecoderBlock gradients. As AC-03 for the block (grad_x, grad_context and every parameter), with dropout 0: manual mode
against central finite differences (float64, relative 1e-6) on both backends, auto mode and torch against numpy manual within 1e-9; with
dropout above 0 in training manual and auto agree from the same seed (within 1e-9), the masks held fixed for the finite differences."""

import numpy as np
import pytest

import f14common as common

FD_CASES = ['layer_causal', 'rms_causal', 'layer_noncausal', 'rms_h1_t1_s1', 'layer_h4']


def reference(case_id, dropout = 0.0, seed = None):
    common.setup('numpy', 'manual', 'float64')
    case  = common.BLOCK_CASES[case_id]
    block = common.make_decoder(case, dropout = dropout)
    x, c  = common.inputs_for(case)
    r     = common.upstream_for(case)
    return case, x, c, r, common.manual_pass(block, x, c, r, True, seed)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('case_id', FD_CASES)
def test_ac05_manual_gradients_agree_with_finite_differences(backend_name, case_id):
    """AC-05: in manual mode grad_x, grad_context and every parameter gradient of the block equal central finite differences of
    sum(output * r) (float64, relative 1e-6), on numpy and torch, for each normalization, causal and units case; backward returns a list of
    two arrays shaped like x and the context."""
    common.setup(backend_name, 'manual', 'float64')
    case  = common.BLOCK_CASES[case_id]
    block = common.make_decoder(case)
    x, c  = common.inputs_for(case)
    r     = common.upstream_for(case)
    out, gx, gc, pg = common.manual_pass(block, x, c, r)
    assert gx.shape == x.shape and gc.shape == c.shape
    assert sorted(pg) == sorted(common.short(block, p) for p in block.parameters())
    assert all(g is not None and np.all(np.isfinite(g)) for g in pg.values())
    common.fd_check(block, x, c, r, gx, gc, pg, 1e-6, label = case_id)


@pytest.mark.parametrize('config', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('case_id', ['layer_causal', 'rms_causal', 'layer_noncausal', 'rms_h1_t1_s1', 'layer_h4'])
def test_ac05_every_mode_and_backend_gives_the_numpy_manual_gradients(config, case_id):
    """AC-05: output, grad_x, grad_context and every parameter gradient of numpy-auto, torch-manual and torch-auto equal those of
    numpy-manual (same weights by name) within 1e-9 (float64), dropout 0."""
    backend_name, mode = config
    case, x, c, r, ref = reference(case_id)
    common.setup(backend_name, mode, 'float64')
    other = common.make_decoder(case)
    out, gx, gc, pg = common.pass_for(mode, other, x, c, r, backend_name)
    common.assert_close(out, ref[0], 1e-9, 'output')
    common.assert_close(gx, ref[1], 1e-9, 'grad_x')
    common.assert_close(gc, ref[2], 1e-9, 'grad_context')
    assert sorted(pg) == sorted(ref[3])
    for name, want in ref[3].items():
        assert pg[name] is not None, name
        common.assert_close(pg[name], want, 1e-9, name)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac05_the_context_gradient_comes_from_the_cross_attention_sublayer(backend_name):
    """AC-05 / section 4: grad_context is the one the cross_attention sublayer returns: backward through the block with the three other
    contributions removed is not possible from outside, so check the consequence: the block's grad_context equals the context gradient
    computed by finite differences, is not zero, and with the cross_attention key and value weights zeroed it is zero (the context then has no
    path to the output)."""
    common.setup(backend_name, 'manual', 'float64')
    case  = common.BLOCK_CASES['layer_causal']
    block = common.make_decoder(case)
    x, c  = common.inputs_for(case)
    r     = common.upstream_for(case)
    _, gx, gc, pg = common.manual_pass(block, x, c, r)
    assert np.max(np.abs(gc)) > 1e-6
    for p in block.parameters():
        if '/cross_attention/key/weights' in p.name or '/cross_attention/value/weights' in p.name:
            p.value[...] = common.arr(np.zeros(tuple(p.value.shape)))
    _, gx0, gc0, _ = common.manual_pass(block, x, c, r)
    assert np.max(np.abs(gc0)) <= 1e-12


@pytest.mark.parametrize('config', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('norm', ['layer', 'rms'])
def test_ac05_with_dropout_manual_and_auto_agree_from_the_same_seed(config, norm):
    """AC-05: with dropout 0.3 in training, the block run from the same seed gives the same output, grad_x, grad_context and parameter
    gradients (within 1e-9) in numpy-manual, numpy-auto, torch-manual and torch-auto; backends draw different masks, so numpy-auto and
    numpy-manual are compared with each other and torch-auto with torch-manual."""
    backend_name, mode = config
    case = dict(common.BLOCK_CASES['layer_causal'], norm = norm)
    x, c = common.inputs_for(case)
    r    = common.upstream_for(case)
    common.setup(backend_name, 'manual', 'float64')
    ref  = common.manual_pass(common.make_decoder(case, dropout = 0.3), x, c, r, True, seed = 21)
    common.setup(backend_name, mode, 'float64')
    block = common.make_decoder(case, dropout = 0.3)
    out, gx, gc, pg = common.pass_for(mode, block, x, c, r, backend_name, True, 21)
    common.assert_close(out, ref[0], 1e-9, 'output')
    common.assert_close(gx, ref[1], 1e-9, 'grad_x')
    common.assert_close(gc, ref[2], 1e-9, 'grad_context')
    assert sorted(pg) == sorted(ref[3])
    for name, want in ref[3].items():
        common.assert_close(pg[name], want, 1e-9, name)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac05_with_dropout_manual_gradients_agree_with_finite_differences_with_fixed_masks(backend_name):
    """AC-05: with dropout 0.3 in training, the manual gradients agree with central finite differences of the function with the masks of the
    pass held fixed: the finite differences are taken on the numpy formula with the masks the Dropout sublayers drew (float64, relative 1e-6)."""
    common.setup(backend_name, 'manual', 'float64', seed = 13)
    case  = dict(common.BLOCK_CASES['layer_causal'])
    block = common.make_decoder(case, dropout = 0.3)
    x, c  = common.inputs_for(case)
    r     = common.upstream_for(case)
    out, gx, gc, pg = common.manual_pass(block, x, c, r, True)
    sub   = {s.name.split('/')[-1]: s for s in block.sublayers()}
    masks = [common.to_np(sub['dropout_{}'.format(i)].mask) for i in (1, 2, 3)]
    base  = common.param_arrays(block)

    def f(p, xv, cv):
        return float(np.sum(common.block_ref(xv, cv, p, case['heads'], case['causal'], case['norm'], case['act'], masks)[0] * r))

    common.assert_rel(gx, common.fd_grad(lambda v: f(base, v, c), x), 1e-6, 'grad_x')
    common.assert_rel(gc, common.fd_grad(lambda v: f(base, x, v), c), 1e-6, 'grad_context')
    for name, value in base.items():
        def probe(v, name = name):
            q = dict(base)
            q[name] = v
            return f(q, x, c)

        common.assert_rel(pg[name], common.fd_grad(probe, value), 1e-6, name)
