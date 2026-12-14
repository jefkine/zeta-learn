# -*- coding: utf-8 -*-
"""FEAT-003 AC-08: hand-written backward (manual mode, float64, numpy) against central differences and the closed forms of section 4."""

import numpy as np
import pytest

import f3common as common

KINDS = common.KINDS


def prepared(kind, x, seed = 5, eps = None):
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer(kind, x.shape[1:], eps = eps)
    gamma, beta = common.random_gamma_beta(x.shape[-1], seed)
    common.set_params(layer, gamma, beta if kind == 'ln' else None)
    return layer, gamma, beta


def scalar_loss(layer, x, r):
    return float(np.sum(common.to_np(layer.forward(common.as_input(x), True)) * r))


@pytest.mark.parametrize('d', [1, 6])
@pytest.mark.parametrize('rank', [2, 3, 4])
@pytest.mark.parametrize('kind', KINDS)
def test_ac08_gradients_equal_central_differences(kind, rank, d):
    """AC-08: for ranks 2, 3 and 4 and random gamma / beta, the returned gradient and each parameter gradient of sum(forward(x) * R) agree with central differences (h = 1e-6) within 1e-6."""
    x = common.gaussian(common.shape_for_rank(rank, d), 11)
    x = x + 0.6 * np.sign(x)    # keep every entry away from 0 (D = 1 RMSNorm is smooth but steep near 0)
    r = common.gaussian(x.shape, 12)
    layer, gamma, beta = prepared(kind, x)
    out, dx, pg = common.manual_layer_pass(layer, x, r)
    assert dx.shape == x.shape
    common.assert_close(dx, common.fd_grad(lambda v: scalar_loss(layer, v, r), x), atol = 1e-6, label = 'dx')
    pm = common.param_map(layer)
    for short in pg:
        original = common.to_np(pm[short].value)

        def probe(v, short = short):
            pm[short].value[...] = v
            return scalar_loss(layer, x, r)

        num = common.fd_grad(probe, original)
        pm[short].value[...] = original
        common.assert_close(pg[short], num, atol = 1e-6, label = short)
    assert sorted(pg) == (['beta', 'gamma'] if kind == 'ln' else ['gamma'])


@pytest.mark.parametrize('d', [1, 6])
@pytest.mark.parametrize('rank', [2, 3, 4])
@pytest.mark.parametrize('kind', KINDS)
def test_ac08_gradients_equal_the_closed_forms(kind, rank, d):
    """AC-08: the returned gradient and the parameter gradients equal the closed forms of section 4 within 1e-10 (parameter gradients are sums over every axis but the last)."""
    x = common.gaussian(common.shape_for_rank(rank, d), 13, 1.5)
    r = common.gaussian(x.shape, 14)
    layer, gamma, beta = prepared(kind, x)
    out, dx, pg = common.manual_layer_pass(layer, x, r)
    ref_dx, ref_dgamma, ref_dbeta = common.ref_backward(kind, x, r, gamma, common.DEFAULT_EPS[kind])
    common.assert_close(dx, ref_dx, atol = 1e-10, label = 'dx')
    assert pg['gamma'].shape == (d,)
    common.assert_close(pg['gamma'], ref_dgamma, atol = 1e-10, label = 'gamma.grad')
    if kind == 'ln':
        assert pg['beta'].shape == (d,)
        common.assert_close(pg['beta'], ref_dbeta, atol = 1e-10, label = 'beta.grad')
    else:
        assert 'beta' not in pg


@pytest.mark.parametrize('eps', [1e-2, 1e-8])
@pytest.mark.parametrize('kind', KINDS)
def test_ac08_backward_uses_the_eps_of_the_layer(kind, eps):
    """AC-08: with another eps the gradients equal the closed forms with that eps."""
    x = 0.05 * common.gaussian((3, 2, 6), 15)
    r = common.gaussian(x.shape, 16)
    layer, gamma, beta = prepared(kind, x, eps = eps)
    out, dx, pg = common.manual_layer_pass(layer, x, r)
    ref_dx, ref_dgamma, _ = common.ref_backward(kind, x, r, gamma, eps)
    common.assert_close(dx, ref_dx, atol = 1e-8, rtol = 1e-9, label = 'dx')
    common.assert_close(pg['gamma'], ref_dgamma, atol = 1e-10, label = 'gamma.grad')


@pytest.mark.parametrize('rows', ['zero', 'constant', 'both'])
@pytest.mark.parametrize('rank', [2, 3])
@pytest.mark.parametrize('kind', KINDS)
def test_ac08_degenerate_rows_give_finite_outputs_and_gradients(kind, rank, rows):
    """AC-08 / section 3: for an all-zero row and for a constant row the output, the input gradient and the parameter gradients are finite, and equal the closed forms (within 1e-10, 1e-8 relative)."""
    x = common.gaussian(common.shape_for_rank(rank, 5), 17)
    flat = x.reshape(-1, 5)
    if rows in ('zero', 'both'):
        flat[0] = 0.0
    if rows in ('constant', 'both'):
        flat[1] = -2.25
    x = flat.reshape(x.shape)
    r = common.gaussian(x.shape, 18)
    layer, gamma, beta = prepared(kind, x)
    out, dx, pg = common.manual_layer_pass(layer, x, r)
    for a in [out, dx] + [v for v in pg.values()]:
        assert np.all(np.isfinite(a))
    ref_dx, ref_dgamma, ref_dbeta = common.ref_backward(kind, x, r, gamma, common.DEFAULT_EPS[kind])
    common.assert_close(dx, ref_dx, atol = 1e-10, rtol = 1e-8, label = 'dx')
    common.assert_close(pg['gamma'], ref_dgamma, atol = 1e-10, rtol = 1e-8, label = 'gamma.grad')
    if kind == 'ln':
        common.assert_close(pg['beta'], ref_dbeta, atol = 1e-10, rtol = 1e-8, label = 'beta.grad')


@pytest.mark.parametrize('kind', KINDS)
def test_ac08_all_zero_input_forward_values(kind):
    """AC-08 / section 3: on an all-zero input LayerNormalization gives beta and RMSNorm gives zeros, finite."""
    x = np.zeros((2, 3, 4))
    layer, gamma, beta = prepared(kind, x)
    out = common.to_np(layer.forward(common.as_input(x), True))
    assert np.all(np.isfinite(out))
    assert np.allclose(out, np.broadcast_to(beta, x.shape) if kind == 'ln' else 0.0, rtol = 0, atol = 1e-12)


@pytest.mark.parametrize('rank', [2, 3, 4])
@pytest.mark.parametrize('kind', KINDS)
def test_ac08_frozen_layer_returns_the_input_gradient_and_sets_no_parameter_gradient(kind, rank):
    """AC-08 / section 8: with trainable = False backward still returns the same input gradient and sets no parameter gradient; every parameter reports trainable False; trainable = True again restores both."""
    x = common.gaussian(common.shape_for_rank(rank, 6), 19)
    r = common.gaussian(x.shape, 20)
    layer, gamma, beta = prepared(kind, x)
    _, dx_trained, pg = common.manual_layer_pass(layer, x, r)
    assert all(v is not None for v in pg.values())
    for p in layer.parameters():
        p.grad = None
    layer.trainable = False
    assert layer.trainable is False and all(p.trainable is False for p in layer.parameters())
    _, dx_frozen, pg_frozen = common.manual_layer_pass(layer, x, r)
    assert np.array_equal(dx_frozen, dx_trained)
    assert all(v is None for v in pg_frozen.values()), pg_frozen
    layer.trainable = True
    assert all(p.trainable is True for p in layer.parameters())
    _, _, pg_again = common.manual_layer_pass(layer, x, r)
    assert all(v is not None for v in pg_again.values())
