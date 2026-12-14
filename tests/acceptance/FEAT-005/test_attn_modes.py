# -*- coding: utf-8 -*-
"""FEAT-005 AC-09: modes and backends. From the same weights the tape gradients equal the manual ones, torch equals numpy (forward,
manual and auto gradients), no hand-written backward runs in auto mode, and attention_weights is a plain (untraced) array in every
configuration, also after train_on_batch."""

import numpy as np
import pytest

import f5common as common

T, D, N = 5, 4, 2
TOL     = {'float64': 1e-8, 'float32': 1e-4}


def data(seed = 33):
    return common.gaussian((N, T, D), seed, 1.2), common.gaussian((N, T, D), seed + 1)


def layer_for(kind, causal):
    return common.make_layer(kind, D, built_len = T, heads = 2, causal = causal, seed = 17)


# ------------------------------------------------------------------ tape against manual

@pytest.mark.parametrize('causal', [False, True], ids = ['full', 'causal'])
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac09_tape_gradients_equal_manual_gradients_of_the_layer(kind, causal):
    """AC-09: on numpy (float64) from the same weights the tape's gradients (input and every parameter) equal the hand-written backward's within 1e-8, and so do the outputs."""
    x, r = data()
    common.setup('numpy', 'manual', 'float64')
    layer = layer_for(kind, causal)
    out_m, dx_m, pg_m = common.manual_pass(layer, x, r)
    common.setup('numpy', 'auto', 'float64')
    out_a, dx_a, pg_a = common.auto_pass(layer, x, r, 'numpy')
    common.assert_close(out_a, out_m, 1e-8, 'forward')
    common.assert_close(dx_a, dx_m, 1e-8, 'dx')
    assert sorted(pg_a) == sorted(pg_m)
    for n in pg_m:
        common.assert_close(pg_a[n], pg_m[n], 1e-8, n)


@pytest.mark.parametrize('causal', [False, True], ids = ['full', 'causal'])
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac09_engine_gradients_of_both_modes_agree_and_equal_the_closed_form(kind, causal):
    """AC-09: through the differentiation engines (a one-layer model, loss = mean over the batch of sum(y * R)) the numpy tape engine and the manual engine give parameter gradients that agree within 1e-8, and equal the closed form of section 4 divided by the batch size within 1e-9."""
    x, r = data()
    results = {}
    for mode in ('manual', 'auto'):
        common.setup('numpy', mode, 'float64')
        layer = layer_for(kind, causal)
        model = common.one_layer_model(layer, (T, D))
        common.seed_layer(layer, 17)
        _, grads = common.engine_grads(model, x, r, objective = common.DotObjective())
        results[mode] = grads
        ref = common.ref_for(layer, kind, 2, causal)
    assert sorted(results['manual']) == sorted(results['auto']) and results['manual']
    for n in results['manual']:
        common.assert_close(results['auto'][n], results['manual'][n], 1e-8, n)
    _, grads_ref = ref.backward(x, r)
    prefix = layer.name + '/'
    for n, g in grads_ref.items():
        common.assert_close(results['manual'][prefix + n], g / N, 1e-9, n)


# ------------------------------------------------------------------ torch against numpy

@pytest.mark.parametrize('mode', ['manual', 'auto'])
@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('causal', [False, True], ids = ['full', 'causal'])
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac09_torch_forward_and_gradients_equal_numpy(kind, causal, dtype, mode):
    """AC-09: on torch the forward output, attention_weights, input gradient and parameter gradients, in manual and in auto mode, equal numpy's (manual) from the same weights within 1e-8 (float64) and 1e-4 (float32)."""
    common.need('torch')
    x, r = data()
    common.setup('numpy', 'manual', dtype)
    ref_layer = layer_for(kind, causal)
    out_n, dx_n, pg_n = common.manual_pass(ref_layer, x, r)
    w_n = common.to_np(ref_layer.attention_weights)
    common.setup('torch', mode, dtype)
    layer = layer_for(kind, causal)
    out, dx, pg = common.pass_for(mode, layer, x, r, 'torch')
    common.assert_close(out, out_n, TOL[dtype], 'forward')
    common.assert_close(dx, dx_n, TOL[dtype], 'dx')
    assert sorted(pg) == sorted(pg_n)
    for n in pg_n:
        common.assert_close(pg[n], pg_n[n], TOL[dtype], n)
    if mode == 'manual':
        common.assert_close(layer.attention_weights, w_n, TOL[dtype], 'attention_weights')


@pytest.mark.parametrize('mode', ['manual', 'auto'])
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac09_torch_engine_gradients_equal_numpy_engine_gradients(kind, mode):
    """AC-09: the engine gradients (loss = mean over the batch of sum(y * R)) on torch, in manual and auto mode, equal those of the numpy manual engine within 1e-8 (float64), for a causal layer."""
    common.need('torch')
    x, r = data()
    common.setup('numpy', 'manual', 'float64')
    layer = layer_for(kind, True)
    model = common.one_layer_model(layer, (T, D))
    common.seed_layer(layer, 17)
    loss_n, g_n = common.engine_grads(model, x, r, objective = common.DotObjective())
    common.setup('torch', mode, 'float64')
    layer = layer_for(kind, True)
    model = common.one_layer_model(layer, (T, D))
    common.seed_layer(layer, 17)
    loss, g = common.engine_grads(model, x, r, objective = common.DotObjective())
    assert abs(float(loss) - float(loss_n)) <= 1e-8
    assert sorted(g) == sorted(g_n)
    for n in g_n:
        common.assert_close(g[n], g_n[n], 1e-8, n)


# ------------------------------------------------------------------ no hand-written backward in auto mode

def small_model(kind, backend_name, mode, seed = 3):
    from ztlearn.dl.layers import Dense
    from ztlearn.dl.models import Sequential
    common.setup(backend_name, mode, 'float64')
    layer = common.layer_class(kind)(causal = True) if kind == 'attn' else common.layer_class(kind)(2, causal = True)
    model = Sequential(init_method = 'he_uniform')
    model.add(Dense(D, input_shape = (T, 3)))
    model.add(layer)
    model.add(Dense(3))
    model.compile(loss = 'mse', optimizer = common.optimizer(0.05))
    common.seed_model(model, seed)
    return model, layer


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac09_auto_mode_never_calls_a_hand_written_backward(monkeypatch, kind, backend_name):
    """AC-09: in auto mode on either backend a training batch of Dense, attention layer, Dense runs with the backward of every layer class (the Dense sublayers included), every activation and every objective replaced by a function that raises, and changes every parameter."""
    common.need(backend_name)
    model, layer = small_model(kind, backend_name, 'auto')
    common.forbid_manual_backward(monkeypatch, model)
    before = common.param_values(model)
    x, y = common.gaussian((6, T, 3), 51), common.gaussian((6, T, 3), 52)
    loss, _ = model.train_on_batch(x, y, epoch_num = 1, batch_num = 0, batch_size = 6)
    assert np.isfinite(loss)
    after = common.param_values(model)
    assert sorted(before) == sorted(after)
    assert all(not np.array_equal(before[n], after[n]) for n in before), [n for n in before if np.array_equal(before[n], after[n])]


@pytest.mark.parametrize('kind', common.KINDS)
def test_ac09_the_replacement_is_effective_in_manual_mode(monkeypatch, kind):
    """AC-09 (control): with the same replacement, manual mode fails, so the test above is not vacuous."""
    model, layer = small_model(kind, 'numpy', 'manual')
    common.forbid_manual_backward(monkeypatch, model)
    with pytest.raises(AssertionError):
        model.train_on_batch(common.gaussian((6, T, 3), 51), common.gaussian((6, T, 3), 52), epoch_num = 1, batch_num = 0, batch_size = 6)


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac09_manual_and_auto_training_agree_with_numpy_manual(kind, backend_name, mode):
    """AC-09: three training steps (adam) of Dense, attention layer, Dense from the same seeded weights give the same parameters in every configuration as numpy manual within 1e-6 (float64)."""
    common.need(backend_name)

    def trained(bn, md):
        model, _ = small_model(kind, bn, md)
        x, y = common.gaussian((6, T, 3), 51), common.gaussian((6, T, 3), 52)
        for i in range(3):
            model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = 6)
        return common.param_values(model)

    want, got = trained('numpy', 'manual'), trained(backend_name, mode)
    assert sorted(want) == sorted(got)
    for n in want:
        common.assert_close(got[n], want[n], 1e-6, n)


# ------------------------------------------------------------------ attention_weights is plain

@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac09_attention_weights_is_a_plain_array_after_a_forward_pass_in_every_configuration(kind, backend_name, mode):
    """AC-09 / FR-07: after a plain forward pass, and after a forward pass the engine of the mode traces (the tape on numpy, tensors that require gradients on torch), attention_weights is an untraced array (not a Variable; a tensor without graph on torch) of the right shape."""
    common.need(backend_name)
    common.setup(backend_name, mode, 'float64')
    layer = layer_for(kind, True)
    x, r = data()
    layer.forward(common.as_input(x), True)
    assert common.is_plain(layer.attention_weights)
    common.auto_pass(layer, x, r, backend_name) if mode == 'auto' else None
    assert common.is_plain(layer.attention_weights)
    assert tuple(layer.attention_weights.shape) == ((N, T, T) if kind == 'attn' else (N, 2, T, T))


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac09_attention_weights_is_a_plain_array_after_train_on_batch(kind, backend_name, mode):
    """AC-09 / FR-07: after train_on_batch (and so after the engine's release) attention_weights of the layer in the model is a plain untraced array of the shape of the batch, in every configuration."""
    common.need(backend_name)
    model, layer = small_model(kind, backend_name, mode)
    assert layer.attention_weights is None
    model.train_on_batch(common.gaussian((6, T, 3), 51), common.gaussian((6, T, 3), 52), epoch_num = 1, batch_num = 0, batch_size = 6)
    assert layer.attention_weights is not None and common.is_plain(layer.attention_weights)
    assert tuple(layer.attention_weights.shape) == ((6, T, T) if kind == 'attn' else (6, 2, T, T))
    assert np.all(np.isfinite(common.to_np(layer.attention_weights)))


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac09_attention_weights_is_a_plain_array_inside_an_engine_pass(kind, backend_name):
    """AC-09 / FR-07: in auto mode, the attention_weights kept by the layer during the engine's forward pass (read by an objective that looks at it) is not a traced value, and it equals the loop reference weights of that pass (1e-8)."""
    common.need(backend_name)
    common.setup(backend_name, 'auto', 'float64')
    layer = layer_for(kind, True)
    model = common.one_layer_model(layer, (T, D))
    common.seed_layer(layer, 17)
    x, r = data()
    seen = {}

    class Spy(common.DotObjective):
        def forward(self, predictions, labels):
            seen['plain'] = common.is_plain(layer.attention_weights)
            seen['weights'] = common.to_np(layer.attention_weights)
            return super().forward(predictions, labels)

    common.engine_grads(model, x, r, objective = Spy())
    assert seen['plain']
    common.assert_close(seen['weights'], common.ref_for(layer, kind, 2, True).forward(x)[1], 1e-8, 'weights')
