# -*- coding: utf-8 -*-
"""FEAT-006 AC-09: modes and backends for all four layers (the block with layer norm, with rms norm and causal). From the same weights the
tape gradients equal the manual ones, torch equals numpy (forward, manual and auto gradients), no hand-written backward runs in auto mode,
the sinusoidal table is not traced, attention_weights is a plain array, and the dropout masks of a seeded backend give the same
gradients in both modes."""

import numpy as np
import pytest

import f6common as common

T, D, N = 5, 4, 2
TOL     = {'float64': 1e-8, 'float32': 1e-4}


def data(seed = 33):
    return common.gaussian((N, T, D), seed, 1.2), common.gaussian((N, T, D), seed + 1)


def layer_for(kind, seed = 17, **kwargs):
    return common.make_layer(kind, D, built_len = T, seed = seed, **kwargs)


# ------------------------------------------------------------------ tape against manual

@pytest.mark.parametrize('kind', common.KINDS)
def test_ac09_tape_gradients_equal_manual_gradients_of_the_layer(kind):
    """AC-09: on numpy (float64) from the same weights the tape's gradients (input and every parameter) equal the hand-written backward's within 1e-8, and so do the outputs."""
    x, r = data()
    common.setup('numpy', 'manual', 'float64')
    layer = layer_for(kind)
    out_m, dx_m, pg_m = common.manual_pass(layer, x, r)
    common.setup('numpy', 'auto', 'float64')
    out_a, dx_a, pg_a = common.auto_pass(layer, x, r, 'numpy')
    common.assert_close(out_a, out_m, 1e-8, 'forward')
    common.assert_close(dx_a, dx_m, 1e-8, 'dx')
    assert sorted(pg_a) == sorted(pg_m) and len(pg_m) == len(layer.parameters())
    for n in pg_m:
        assert pg_a[n] is not None and pg_m[n] is not None, n
        common.assert_close(pg_a[n], pg_m[n], 1e-8, n)


@pytest.mark.parametrize('kind', [k for k in common.KINDS if k != 'penc'])
def test_ac09_engine_gradients_of_both_modes_agree(kind):
    """AC-09: through the differentiation engines (a one-layer model, loss = mean over the batch of sum(y * R)) the numpy tape engine and the manual engine give parameter gradients that agree within 1e-8 (every parameter present)."""
    x, r = data()
    results = {}
    for mode in ('manual', 'auto'):
        common.setup('numpy', mode, 'float64')
        layer = common.construct(kind)
        model = common.one_layer_model(layer, (T, D))
        common.seed_layer(layer, 17)
        _, results[mode] = common.engine_grads(model, x, r, objective = common.DotObjective())
    assert sorted(results['manual']) == sorted(results['auto']) and len(results['manual']) == len(layer.parameters()) > 0
    for n in results['manual']:
        common.assert_close(results['auto'][n], results['manual'][n], 1e-8, n)


# ------------------------------------------------------------------ torch against numpy

@pytest.mark.parametrize('mode', ['manual', 'auto'])
@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac09_torch_forward_and_gradients_equal_numpy(kind, dtype, mode):
    """AC-09: on torch the forward output, input gradient and parameter gradients, in manual and in auto mode, equal numpy's (manual) from the same weights within 1e-8 (float64) and 1e-4 (float32)."""
    common.need('torch')
    x, r = data()
    common.setup('numpy', 'manual', dtype)
    ref_layer = layer_for(kind)
    out_n, dx_n, pg_n = common.manual_pass(ref_layer, x, r)
    common.setup('torch', mode, dtype)
    layer = layer_for(kind)
    out, dx, pg = common.pass_for(mode, layer, x, r, 'torch')
    common.assert_close(out, out_n, TOL[dtype], 'forward')
    common.assert_close(dx, dx_n, TOL[dtype], 'dx')
    assert sorted(pg) == sorted(pg_n)
    for n in pg_n:
        assert pg[n] is not None, n
        common.assert_close(pg[n], pg_n[n], TOL[dtype], n)


@pytest.mark.parametrize('mode', ['manual', 'auto'])
@pytest.mark.parametrize('kind', [k for k in common.KINDS if k != 'penc'])
def test_ac09_torch_engine_gradients_equal_numpy_engine_gradients(kind, mode):
    """AC-09: the engine gradients (loss = mean over the batch of sum(y * R)) on torch, in manual and auto mode, equal those of the numpy manual engine within 1e-8 (float64)."""
    common.need('torch')
    x, r = data()
    grads = {}
    for backend_name, md in (('numpy', 'manual'), ('torch', mode)):
        common.setup(backend_name, md, 'float64')
        layer = common.construct(kind)
        model = common.one_layer_model(layer, (T, D))
        common.seed_layer(layer, 17)
        grads[backend_name] = common.engine_grads(model, x, r, objective = common.DotObjective())
    assert abs(float(grads['torch'][0]) - float(grads['numpy'][0])) <= 1e-8
    assert sorted(grads['torch'][1]) == sorted(grads['numpy'][1]) and grads['numpy'][1]
    for n in grads['numpy'][1]:
        common.assert_close(grads['torch'][1][n], grads['numpy'][1][n], 1e-8, n)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac09_the_block_attention_weights_equal_numpy_on_torch(backend_name):
    """AC-09: block.attention_weights of a causal block on torch (manual) equals numpy's within 1e-8 (float64)."""
    common.need(backend_name)
    x, _ = data()
    common.setup('numpy', 'manual', 'float64')
    layer = layer_for('causal')
    common.forward_np(layer, x)
    want = common.to_np(layer.attention_weights)
    common.setup(backend_name, 'manual', 'float64')
    layer = layer_for('causal')
    common.forward_np(layer, x)
    common.assert_close(layer.attention_weights, want, 1e-8, 'attention_weights')


# ------------------------------------------------------------------ no hand-written backward in auto mode

def small_model(kind, backend_name, mode, seed = 3):
    from ztlearn.dl.layers import Dense
    from ztlearn.dl.models import Sequential
    common.setup(backend_name, mode, 'float64')
    layer = common.construct(kind)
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
    """AC-09: in auto mode on either backend a training batch of Dense, the layer, Dense runs with the backward of every layer class (the sublayers included), every activation and every objective replaced by a function that raises, and changes every parameter."""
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


def test_ac09_the_replacement_is_effective_in_manual_mode(monkeypatch):
    """AC-09 (control): with the same replacement, manual mode fails for the block, so the test above is not vacuous."""
    model, layer = small_model('block', 'numpy', 'manual')
    common.forbid_manual_backward(monkeypatch, model)
    with pytest.raises(AssertionError):
        model.train_on_batch(common.gaussian((6, T, 3), 51), common.gaussian((6, T, 3), 52), epoch_num = 1, batch_num = 0, batch_size = 6)


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac09_manual_and_auto_training_agree_with_numpy_manual(kind, backend_name, mode):
    """AC-09: three training steps (adam) of Dense, the layer, Dense from the same seeded weights give the same parameters in every configuration as numpy manual within 1e-6 (float64)."""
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


# ------------------------------------------------------------------ the table is not traced

def test_ac09_the_sinusoidal_table_is_not_traced_on_the_tape():
    """AC-09 / section 4: in auto mode on numpy a PositionalEncoding forward pass on a traced input records only values that depend on the input (every recorded Variable has the batch shape (3, 5, 4), none has the shape of the table), and the gradient with respect to the input equals the upstream gradient exactly."""
    from ztlearn import autodiff
    from ztlearn import backend as B
    common.setup('numpy', 'auto', 'float64')
    layer = layer_for('penc')
    x, r = common.gaussian((3, 5, D), 1), common.gaussian((3, 5, D), 2)
    xv = autodiff.Variable(x.copy())
    with autodiff.record(layer.parameters()) as rec:
        out = layer.forward(xv, True)
        shapes = [tuple(v.shape) for v in rec.tape]
        s = B.sum(out * r)
    assert shapes and all(sh == (3, 5, D) for sh in shapes), shapes
    autodiff.backward(s, [xv])
    assert np.array_equal(common.to_np(xv.grad), r)
    common.assert_close(common.to_np(out.value), x + common.pe_table(5, D), 1e-10, 'traced forward value')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac09_positional_encoding_gradient_in_auto_mode_is_the_upstream_gradient(backend_name):
    """AC-09: in auto mode on either backend the gradient of sum(PositionalEncoding(x) * R) with respect to x is R (within 1e-12) and the layer has no parameter."""
    common.need(backend_name)
    common.setup(backend_name, 'auto', 'float64')
    layer = layer_for('penc')
    x, r = data()
    out, dx, pg = common.auto_pass(layer, x, r, backend_name)
    common.assert_close(dx, r, 1e-12, 'dx')
    assert pg == {}
    common.assert_close(out, x + common.pe_table(T, D), 1e-10, 'forward')


# ------------------------------------------------------------------ attention_weights is plain

@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac09_block_attention_weights_is_a_plain_array_in_every_configuration(backend_name, mode):
    """AC-09 / FR-07: after a plain forward pass, after a pass the engine of the mode traces, and after train_on_batch, block.attention_weights is an untraced array (not a Variable; a tensor without graph on torch) of shape (N, h, T, T) with finite values."""
    common.need(backend_name)
    common.setup(backend_name, mode, 'float64')
    layer = layer_for('causal')
    x, r = data()
    layer.forward(common.as_input(x), True)
    assert common.is_plain(layer.attention_weights)
    if mode == 'auto':
        common.auto_pass(layer, x, r, backend_name)
        assert common.is_plain(layer.attention_weights)
    assert tuple(layer.attention_weights.shape) == (N, 2, T, T)
    model, blk = small_model('causal', backend_name, mode)
    assert blk.attention_weights is None
    model.train_on_batch(common.gaussian((6, T, 3), 51), common.gaussian((6, T, 3), 52), epoch_num = 1, batch_num = 0, batch_size = 6)
    assert blk.attention_weights is not None and common.is_plain(blk.attention_weights)
    assert tuple(blk.attention_weights.shape) == (6, 2, T, T) and np.all(np.isfinite(common.to_np(blk.attention_weights)))


# ------------------------------------------------------------------ dropout and the modes

@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac09_with_dropout_a_seeded_backend_gives_the_same_gradients_in_both_modes(backend_name):
    """AC-09 / section 8: for a block with dropout = 0.3 and training = True, after B.seed(5) the forward value, the input gradient and the parameter gradients of the auto mode equal those of the manual mode on the same backend (same masks, from the same seeded generator) within 1e-8, on numpy and on torch."""
    from ztlearn import backend as B
    common.need(backend_name)
    x, r = data()
    results = {}
    for md in ('manual', 'auto'):
        common.setup(backend_name, md, 'float64')
        layer = layer_for('block', dropout = 0.3)
        B.seed(5)
        results[md] = common.pass_for(md, layer, x, r, backend_name)
    out_m, dx_m, pg_m = results['manual']
    out_a, dx_a, pg_a = results['auto']
    assert np.any(out_m != common.forward_np(layer, x, False))
    common.assert_close(out_a, out_m, 1e-8, 'forward')
    common.assert_close(dx_a, dx_m, 1e-8, 'dx')
    assert sorted(pg_a) == sorted(pg_m)
    for n in pg_m:
        common.assert_close(pg_a[n], pg_m[n], 1e-8, n)
