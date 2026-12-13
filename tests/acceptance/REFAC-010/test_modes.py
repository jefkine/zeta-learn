# -*- coding: utf-8 -*-
"""REFAC-010 AC-07, AC-08 and AC-09: modes and backends, training equivalence with the values recorded from commit e2a2e47,
and float32. Models are layer -> Flatten -> Dense(3, softmax) with weights from seeded numpy generators (same on every
backend), compiled with categorical_crossentropy and adam."""

import json
import os

import numpy as np
import pytest

import r10common as common

with open(os.path.join(common.HERE, 'recorded_e2a2e47.json')) as _f:
    RECORDED = json.load(_f)

# AC-07 compares the engine of the auto mode with the hand-written backward pass. A traced forward pass has no truncation:
# the gradient of a RNN whose bptt_truncate is smaller than the number of steps is the truncated one in manual mode only
# (see the report: gap in AC-07). Those configurations (rnn truncation 1 and 5 with 8 steps) are therefore not compared.
NOT_COMPARABLE = {('rnn', 1, 'std'), ('rnn', 5, 'std')}
CONFIGS_07 = [c for c in common.all_configs() if c not in NOT_COMPARABLE]
IDS_07     = [common.config_id(*c) for c in CONFIGS_07]


def grads_for(kind, trunc, shape_key, backend_name, mode):
    model = common.build_model(kind, trunc, shape_key, backend_name = backend_name, floatx = 'float64', mode = mode)
    x, y  = common.model_data(kind, shape_key)
    b     = common.SHAPES[shape_key]['batch']
    return common.engine_grads(model, x[:b], y[:b])


def assert_grads_close(got, ref, label):
    assert list(got) == list(ref), label
    for name in ref:
        common.assert_close(got[name], ref[name], 1e-9, 1e-12, '{} {}'.format(label, name))


@pytest.mark.parametrize('config', CONFIGS_07, ids = IDS_07)
def test_ac07_numpy_auto_gradients_equal_manual(config):
    """AC-07: parameter gradients from the engine in auto mode on numpy agree with manual within 1e-9 relative plus 1e-12 absolute."""
    loss_m, manual = grads_for(*config, 'numpy', 'manual')
    loss_a, auto   = grads_for(*config, 'numpy', 'auto')
    assert loss_a == pytest.approx(loss_m, rel = 1e-9, abs = 1e-12)
    assert len(manual) >= 4
    assert_grads_close(auto, manual, 'numpy auto')


@pytest.mark.parametrize('config', CONFIGS_07, ids = IDS_07)
def test_ac07_torch_gradients_equal_numpy_manual(config):
    """AC-07: on torch, manual and auto gradients agree with numpy manual (same weights) within the same tolerance."""
    loss_ref, ref = grads_for(*config, 'numpy', 'manual')
    for mode in ('manual', 'auto'):
        loss, got = grads_for(*config, 'torch', mode)
        assert loss == pytest.approx(loss_ref, rel = 1e-9, abs = 1e-12), mode
        assert_grads_close(got, ref, 'torch ' + mode)


@pytest.mark.parametrize('backend_name', ['numpy', 'torch'])
@pytest.mark.parametrize('kind,trunc', [('rnn', 5), ('gru', None), ('lstm', None)])
def test_ac07_auto_training_never_calls_a_hand_written_backward(monkeypatch, backend_name, kind, trunc):
    """AC-07: in auto mode training runs with every layer backward (and activation / objective backward) replaced by a function that
    raises; the parameters change and stay finite."""
    model = common.build_model(kind, trunc, 'train', backend_name = backend_name, floatx = 'float64', mode = 'auto')
    common.forbid_manual_backward(monkeypatch, model)
    before = [common.to_np(p.value) for p in model.parameters()]
    stats  = common.train_steps(model, kind, 'train', 3)
    assert all(np.isfinite(l) for l, a in stats)
    after = [common.to_np(p.value) for p in model.parameters()]
    assert any(not np.array_equal(a, b) for a, b in zip(before, after))


def test_ac07_manual_mode_does_call_the_layer_backward(monkeypatch):
    """AC-07 (control): the raising replacement is effective, i.e. manual mode fails with it (the test above is not vacuous)."""
    model = common.build_model('gru', None, 'train', backend_name = 'numpy', floatx = 'float64', mode = 'manual')
    common.forbid_manual_backward(monkeypatch, model)
    with pytest.raises(AssertionError):
        common.train_steps(model, 'gru', 'train', 1)


# ------------------------------------------------------------------ AC-08

TRAINING = [('rnn', 5), ('gru', None), ('lstm', None)]
CONFIGURATIONS = [('numpy', 'manual'), ('numpy', 'auto'), ('torch', 'manual'), ('torch', 'auto')]


@pytest.mark.parametrize('backend_name,mode', CONFIGURATIONS)
@pytest.mark.parametrize('kind,trunc', TRAINING)
def test_ac08_training_matches_the_reference(backend_name, mode, kind, trunc):
    """AC-08: 5 train_on_batch calls with adam from the stored weights: losses and final parameters agree with the e2a2e47 values
    within 1e-9 relative plus 1e-9 absolute, in manual and auto mode on numpy and on torch. (The RNN sees 5 steps, so its
    truncation of 5 cuts nothing and the traced gradient of the auto mode is the same.)"""
    ref   = RECORDED['training'][kind]
    model = common.build_model(kind, trunc, 'train', backend_name = backend_name, floatx = 'float64', mode = mode)
    stats = common.train_steps(model, kind, 'train', 5)
    want_losses = [float.fromhex(h) for h in ref['losses']]
    assert len(stats) == 5
    assert np.allclose([float(l) for l, a in stats], want_losses, rtol = 1e-9, atol = 1e-9), ([l for l, a in stats], want_losses)
    params = model.parameters()
    assert [p.name for p in params] == [n for n, _ in ref['parameters']]
    for p, (name, enc) in zip(params, ref['parameters']):
        got = common.to_np(p.value)
        assert got.dtype == np.float64 and got.shape == tuple(enc['shape']), name
        common.assert_close(got, common.decode(enc), 1e-9, 1e-9, name)


def test_ac08_recorded_losses_are_finite():
    """AC-08 (sanity of the recorded data): 5 finite stored losses per layer kind."""
    for kind, ref in RECORDED['training'].items():
        losses = [float.fromhex(h) for h in ref['losses']]
        assert len(losses) == 5 and all(np.isfinite(losses)), kind


# ------------------------------------------------------------------ AC-09

@pytest.mark.parametrize('mode', ['manual', 'auto'])
@pytest.mark.parametrize('backend_name', ['numpy', 'torch'])
@pytest.mark.parametrize('kind,trunc', TRAINING)
def test_ac09_float32_training_keeps_float32(backend_name, mode, kind, trunc):
    """AC-09: 3 training batches in float32 leave every parameter float32, with a finite loss, on both backends (both modes)."""
    model = common.build_model(kind, trunc, 'std', backend_name = backend_name, floatx = 'float32', mode = mode)
    assert all(common.to_np(p.value).dtype == np.float32 for p in model.parameters())
    stats = common.train_steps(model, kind, 'std', 3)
    assert len(stats) == 3 and all(np.isfinite(l) for l, a in stats)
    for p in model.parameters():
        v = common.to_np(p.value)
        assert v.dtype == np.float32, p.name
        assert np.all(np.isfinite(v)), p.name


@pytest.mark.parametrize('kind,trunc', TRAINING)
def test_ac09_float32_layer_gradients_have_the_value_dtype(kind, trunc):
    """AC-09 / section 4.2: after backward each parameter's grad has the value's shape and dtype (float32), and so has the input
    gradient."""
    from ztlearn import backend as B
    B.set_floatx('float32')
    layer, data = common.build_layer(kind, trunc, 'std')
    out, dx, grads = common.run_layer(layer, data['x'], data['g'])
    assert out.dtype == np.float32 and dx.dtype == np.float32 and dx.shape == data['x'].shape
    for p, g in zip(layer.parameters(), grads):
        assert g.dtype == np.float32 and g.shape == tuple(p.value.shape), p.name
