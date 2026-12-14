# -*- coding: utf-8 -*-
"""FEAT-003 AC-09: the layers in auto mode and on torch. From the same weights the tape engine equals the manual engine, and torch
equals numpy."""

import numpy as np
import pytest

import f3common as common

KINDS = common.KINDS
TOL   = {'float64': 1e-8, 'float32': 1e-4}


def weights(kind, d, seed = 31):
    gamma = np.random.RandomState(seed).uniform(0.5, 1.5, d)
    beta  = np.random.RandomState(seed + 1).uniform(-0.5, 0.5, d)
    return gamma, beta


def run_config(kind, rank, backend_name, mode, dtype):
    """ the layer on a configuration from fixed weights: (loss, {name: parameter gradient}, forward output) """
    common.setup(backend_name, mode, dtype)
    shape = common.shape_for_rank(rank, 6)
    layer = common.layer_class(kind)()
    model = common.one_layer_model(layer, shape[1:])
    gamma, beta = weights(kind, 6)
    common.set_params(layer, gamma, beta if kind == 'ln' else None)
    x = common.gaussian(shape, 33, 1.5)
    r = common.gaussian(shape, 34)
    out = common.to_np(model.forward(common.as_input(x), True))
    loss, grads = common.engine_grads(model, x, r)
    return loss, grads, out


@pytest.mark.parametrize('rank', [2, 3, 4])
@pytest.mark.parametrize('kind', KINDS)
def test_ac09_tape_engine_gradients_equal_the_manual_engine(kind, rank):
    """AC-09: on numpy (float64) the tape engine's gradients equal the manual engine's within 1e-8, for ranks 2, 3 and 4; the forward output is the same too."""
    loss_m, manual, out_m = run_config(kind, rank, 'numpy', 'manual', 'float64')
    loss_a, auto,   out_a = run_config(kind, rank, 'numpy', 'auto',   'float64')
    assert sorted(manual) == sorted(auto) == sorted(['{}_1/{}'.format(common.CLASS_NAME[kind].lower(), n) for n in (['gamma', 'beta'] if kind == 'ln' else ['gamma'])])
    assert abs(loss_a - loss_m) <= 1e-8
    common.assert_close(out_a, out_m, atol = 1e-8, label = 'forward')
    for n in manual:
        common.assert_close(auto[n], manual[n], atol = 1e-8, label = n)


@pytest.mark.parametrize('rank', [2, 3, 4])
@pytest.mark.parametrize('kind', KINDS)
def test_ac09_manual_engine_gradients_equal_the_closed_forms(kind, rank):
    """AC-09 (control against the loop reference): the manual engine's parameter gradients equal the closed forms of section 4 divided by the batch size (the engine takes the mean over the batch)."""
    shape = common.shape_for_rank(rank, 6)
    loss, grads, _ = run_config(kind, rank, 'numpy', 'manual', 'float64')
    gamma, _ = weights(kind, 6)
    x = common.gaussian(shape, 33, 1.5)
    r = common.gaussian(shape, 34)
    _, dgamma, dbeta = common.ref_backward(kind, x, r, gamma, common.DEFAULT_EPS[kind])
    prefix = common.CLASS_NAME[kind].lower() + '_1/'
    common.assert_close(grads[prefix + 'gamma'], dgamma / shape[0], atol = 1e-10, label = 'gamma')
    if kind == 'ln':
        common.assert_close(grads[prefix + 'beta'], dbeta / shape[0], atol = 1e-10, label = 'beta')


@pytest.mark.parametrize('mode', ['manual', 'auto'])
@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('rank', [2, 3, 4])
@pytest.mark.parametrize('kind', KINDS)
def test_ac09_torch_forward_and_gradients_equal_numpy(kind, rank, dtype, mode):
    """AC-09: on torch, the forward output and the parameter gradients of both modes equal numpy's (manual) from the same weights within 1e-8 (float64) and 1e-4 (float32)."""
    common.need('torch')
    loss_ref, ref, out_ref = run_config(kind, rank, 'numpy', 'manual', dtype)
    loss, got, out         = run_config(kind, rank, 'torch', mode, dtype)
    assert sorted(got) == sorted(ref)
    assert abs(loss - loss_ref) <= TOL[dtype]
    common.assert_close(out, out_ref, atol = TOL[dtype], label = 'forward')
    for n in ref:
        common.assert_close(got[n], ref[n], atol = TOL[dtype], label = n)


@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('rank', [2, 3, 4])
@pytest.mark.parametrize('kind', KINDS)
def test_ac09_input_gradient_of_the_automatic_engine_equals_the_manual_one(kind, rank, backend_name, dtype):
    """AC-09: the input gradient from the automatic engine of the backend (the numpy tape, torch.autograd) equals the hand-written backward's within 1e-8 (float64) / 1e-4 (float32); the outputs agree too."""
    common.need(backend_name)
    shape = common.shape_for_rank(rank, 6)
    x = common.gaussian(shape, 41, 1.5)
    r = common.gaussian(shape, 42)
    gamma, beta = weights(kind, 6)

    common.setup('numpy', 'manual', dtype)
    ref_layer = common.make_layer(kind, shape[1:])
    common.set_params(ref_layer, gamma, beta if kind == 'ln' else None)
    out_m, dx_m, pg_m = common.manual_layer_pass(ref_layer, x, r)

    common.setup(backend_name, 'auto', dtype)
    layer = common.make_layer(kind, shape[1:])
    common.set_params(layer, gamma, beta if kind == 'ln' else None)
    out_a, dx_a, pg_a = common.auto_layer_pass(layer, x, r, backend_name)
    common.assert_close(out_a, out_m, atol = TOL[dtype], label = 'forward')
    common.assert_close(dx_a, dx_m, atol = TOL[dtype], label = 'dx')
    for n in pg_m:
        common.assert_close(pg_a[n], pg_m[n], atol = TOL[dtype], label = n)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('kind', KINDS)
def test_ac09_auto_mode_never_calls_a_hand_written_backward(monkeypatch, kind, backend_name):
    """AC-09: in auto mode on either backend, a training batch of a model with the layer (Dense before it, Dense after it) runs with every layer backward replaced by a function that raises, and changes the parameters."""
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense
    common.need(backend_name)
    common.setup(backend_name, 'auto', 'float64')
    model = Sequential(init_method = 'he_uniform')
    for layer in [Dense(6, input_shape = (5,)), common.layer_class(kind)(), Dense(3)]:
        model.add(layer)
    model.compile(loss = 'mse', optimizer = common.optimizer(0.05))
    common.forbid_manual_backward(monkeypatch, model)
    before = common.param_values(model)
    x, y = common.gaussian((8, 5), 51), common.gaussian((8, 3), 52)
    loss, _ = model.train_on_batch(x, y, epoch_num = 1, batch_num = 0, batch_size = 8)
    assert np.isfinite(loss)
    after = common.param_values(model)
    assert all(not np.array_equal(before[n], after[n]) for n in before), [n for n in before if np.array_equal(before[n], after[n])]


@pytest.mark.parametrize('kind', KINDS)
def test_ac09_the_replacement_is_effective_in_manual_mode(monkeypatch, kind):
    """AC-09 (control): with the same replacement, manual mode fails, so the test above is not vacuous."""
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense
    common.setup('numpy', 'manual', 'float64')
    model = Sequential(init_method = 'he_uniform')
    for layer in [Dense(6, input_shape = (5,)), common.layer_class(kind)(), Dense(3)]:
        model.add(layer)
    model.compile(loss = 'mse', optimizer = common.optimizer(0.05))
    common.forbid_manual_backward(monkeypatch, model)
    with pytest.raises(AssertionError):
        model.train_on_batch(common.gaussian((8, 5), 51), common.gaussian((8, 3), 52), epoch_num = 1, batch_num = 0, batch_size = 8)
