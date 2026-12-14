# -*- coding: utf-8 -*-
"""FEAT-002 AC-12: a causal log-softmax written here from backend functions only (tril mask, where, max, exp, sum, log, then
take_along_axis with integer targets), on both backends in auto mode."""

import math

import numpy as np
import pytest

import f2common as common

N, T = 2, 4


def inputs():
    rng     = np.random.RandomState(21)
    scores  = rng.uniform(-2., 2., (N, T, T))
    targets = np.array([[rng.randint(0, i + 1) for i in range(T)] for _ in range(N)], dtype = np.int64)   # position i may pick columns 0..i
    return scores, targets


def loss_fn(B, scores, targets):
    mask   = B.tril(B.ones((T, T), dtype = 'bool'))
    masked = B.where(mask, scores, -1e9)
    top    = B.max(masked, axis = -1, keepdims = True)
    shift  = masked - top
    lse    = B.log(B.sum(B.exp(shift), axis = -1, keepdims = True))
    logp   = shift - lse
    picked = B.take_along_axis(logp, B.asarray(targets[..., None]), axis = -1)
    return 0.0 - B.sum(picked) * (1.0 / (N * T))


def loop_reference(scores, targets):
    total = 0.0
    for n in range(N):
        for i in range(T):
            row = [scores[n][i][j] for j in range(i + 1)]
            m   = max(row)
            lse = m + math.log(sum(math.exp(v - m) for v in row))
            total += -(scores[n][i][targets[n][i]] - lse)
    return total / (N * T)


def gradient_of(backend_name, scores, targets):
    B = common.setup(backend_name, 'auto', 'float64')
    if backend_name == 'numpy':
        from ztlearn import autodiff
        value = float(common.to_np(loss_fn(B, scores.copy(), targets)))
        grad  = autodiff.gradient(lambda v: loss_fn(B, v, targets))(scores.copy())
        return value, grad
    import torch
    xt   = torch.from_numpy(scores.copy()).requires_grad_(True)
    loss = loss_fn(B, xt, targets)
    grad, = torch.autograd.grad(loss, xt)
    return float(loss.detach()), common.to_np(grad)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac12_causal_log_softmax_loss_and_gradient(backend_name):
    """AC-12: the loss equals the Python-loop reference within 1e-10 and the gradient agrees with central differences within 1e-6, in auto mode on numpy and on torch."""
    common.need(backend_name)
    scores, targets = inputs()
    value, grad = gradient_of(backend_name, scores, targets)
    assert abs(value - loop_reference(scores, targets)) <= 1e-10
    assert grad.shape == scores.shape
    numeric = common.fd_grad(lambda v: loop_reference(v, targets), scores)
    assert np.allclose(grad, numeric, rtol = 0.0, atol = 1e-6), 'max abs diff {:.3g}'.format(float(np.max(np.abs(grad - numeric))))
    upper = np.triu(np.ones((T, T), dtype = bool), 1)
    assert np.all(grad[:, upper] == 0.0), 'masked positions must get no gradient'


def test_ac12_the_backends_agree_on_the_gradient():
    """AC-12: numpy and torch give the same loss and gradient within 1e-10."""
    pytest.importorskip('torch')
    scores, targets = inputs()
    vn, gn = gradient_of('numpy', scores, targets)
    vt, gt = gradient_of('torch', scores, targets)
    assert abs(vn - vt) <= 1e-10 and np.allclose(gn, gt, rtol = 0.0, atol = 1e-10)
