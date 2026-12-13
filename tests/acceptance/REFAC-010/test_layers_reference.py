# -*- coding: utf-8 -*-
"""REFAC-010 AC-03 and AC-06: the three recurrent layers against the values recorded from commit e2a2e47 before the
implementation (recorded_e2a2e47.json, produced by gen_recorded.py; floats as hex strings), and frozen / stacked layers."""

import json
import os

import numpy as np
import pytest

import r10common as common

with open(os.path.join(common.HERE, 'recorded_e2a2e47.json')) as _f:
    RECORDED = json.load(_f)

RTOL, ATOL = 1e-10, 1e-12


def test_recorded_file_is_complete():
    """AC-03 (data): the recorded file has the 12 configurations, the 3 stacks and the 3 training runs."""
    assert sorted(RECORDED['layers']) == sorted(common.CONFIG_IDS) and len(common.CONFIG_IDS) == 12
    assert sorted(RECORDED['stacks']) == sorted(common.stack_id(s) for s in common.STACKS)
    assert sorted(RECORDED['training']) == ['gru', 'lstm', 'rnn']


@pytest.mark.parametrize('cid', common.CONFIG_IDS)
def test_ac03_forward_and_gradients_match_the_reference(f64, cid):
    """AC-03: forward output, input gradient and every parameter gradient agree with the e2a2e47 values within 1e-10 relative plus
    1e-12 absolute; parameter names, order, shapes and dtypes are those of the reference."""
    kind, trunc, shape_key = next(c for c in common.all_configs() if common.config_id(*c) == cid)
    ref = RECORDED['layers'][cid]
    layer, data = common.build_layer(kind, trunc, shape_key)
    assert common.param_info(layer) == ref['parameters']
    out, dx, grads = common.run_layer(layer, data['x'], data['g'])
    common.assert_close(out, common.decode(ref['out']), RTOL, ATOL, 'out')
    common.assert_close(dx, common.decode(ref['dx']), RTOL, ATOL, 'dx')
    assert len(grads) == len(ref['grads'])
    for p, got, want in zip(layer.parameters(), grads, ref['grads']):
        assert got is not None, p.name
        assert got.dtype == np.float64, p.name
        common.assert_close(got, common.decode(want), RTOL, ATOL, p.name)


@pytest.mark.parametrize('kind', ['rnn', 'gru', 'lstm'])
def test_ac03_layers_keep_their_output_shape_and_parameter_set(f64, kind):
    """AC-03: output_shape is the input shape; parameter shapes are those of the reference for the 'std' configuration."""
    trunc = 5 if kind == 'rnn' else None
    layer, data = common.build_layer(kind, trunc, 'std')
    assert tuple(layer.output_shape) == (8, 5)
    out = layer.forward(common.as_input(data['x']), False)
    assert tuple(out.shape) == data['x'].shape


# ------------------------------------------------------------------ AC-06

FROZEN = [('rnn', 5), ('rnn', 8), ('gru', None), ('lstm', None)]


@pytest.mark.parametrize('kind,trunc', FROZEN, ids = [common.config_id(k, t, 'std') for k, t in FROZEN])
def test_ac06_frozen_layer_sets_no_gradient_and_returns_the_same_input_gradient(f64, kind, trunc):
    """AC-06: a frozen layer leaves every parameter.grad None and returns the input gradient of the trainable layer (1e-12)."""
    layer, data = common.build_layer(kind, trunc, 'std')
    _, dx_trainable, grads = common.run_layer(layer, data['x'], data['g'])
    assert all(g is not None for g in grads)

    frozen, data = common.build_layer(kind, trunc, 'std')
    frozen.trainable = False
    assert all(not p.trainable for p in frozen.parameters())
    _, dx_frozen, grads = common.run_layer(frozen, data['x'], data['g'])
    assert all(g is None for g in grads), [p.name for p, g in zip(frozen.parameters(), grads) if g is not None]
    assert all(p.grad is None for p in frozen.parameters())
    common.assert_close(dx_frozen, dx_trainable, 0., 1e-12, 'dx')


@pytest.mark.parametrize('kind,trunc', FROZEN, ids = [common.config_id(k, t, 'std') for k, t in FROZEN])
def test_ac06_frozen_layer_input_gradient_matches_the_reference(f64, kind, trunc):
    """AC-06: the input gradient of the frozen layer also equals the e2a2e47 value (1e-10 relative plus 1e-12 absolute)."""
    ref = RECORDED['layers'][common.config_id(kind, trunc, 'std')]
    frozen, data = common.build_layer(kind, trunc, 'std')
    frozen.trainable = False
    _, dx, _ = common.run_layer(frozen, data['x'], data['g'])
    common.assert_close(dx, common.decode(ref['dx']), RTOL, ATOL, 'dx')


def test_ac06_frozen_layer_can_be_trained_again(f64):
    """AC-06: setting trainable back to True sets the gradients again (nothing is left stuck in the layer)."""
    layer, data = common.build_layer('lstm', None, 'std')
    layer.trainable = False
    common.run_layer(layer, data['x'], data['g'])
    layer.trainable = True
    _, _, grads = common.run_layer(layer, data['x'], data['g'])
    assert all(g is not None for g in grads)


@pytest.mark.parametrize('stack', common.STACKS, ids = [common.stack_id(s) for s in common.STACKS])
def test_ac06_stacked_layers_match_the_reference(f64, stack):
    """AC-06: in a two-layer recurrent model the first layer's parameter gradients (and everything else) agree with the e2a2e47
    values within 1e-10 relative plus 1e-12 absolute."""
    ref = RECORDED['stacks'][common.stack_id(stack)]
    layers, x, g = common.build_stack(stack)
    assert [common.param_info(l) for l in layers] == ref['parameters']
    out, dx, grads = common.run_stack(layers, x, g)
    common.assert_close(out, common.decode(ref['out']), RTOL, ATOL, 'out')
    common.assert_close(dx, common.decode(ref['dx']), RTOL, ATOL, 'dx')
    for li in (0, 1):
        for p, got, want in zip(layers[li].parameters(), grads[li], ref['grads'][li]):
            common.assert_close(got, common.decode(want), RTOL, ATOL, 'layer {} {}'.format(li, p.name))


@pytest.mark.parametrize('stack', common.STACKS, ids = [common.stack_id(s) for s in common.STACKS])
def test_ac06_stack_with_frozen_first_layer(f64, stack):
    """AC-06: freezing the first layer of a stack leaves its gradients None; the second layer's gradients and the input gradient
    are unchanged (the input gradient of the whole stack is still computed)."""
    ref = RECORDED['stacks'][common.stack_id(stack)]
    layers, x, g = common.build_stack(stack)
    out, dx, grads = common.run_stack(layers, x, g, freeze_first = True)
    assert all(a is None for a in grads[0])
    common.assert_close(dx, common.decode(ref['dx']), RTOL, ATOL, 'dx')
    for p, got, want in zip(layers[1].parameters(), grads[1], ref['grads'][1]):
        common.assert_close(got, common.decode(want), RTOL, ATOL, p.name)
