# -*- coding: utf-8 -*-
"""FEAT-002 AC-11: torch.autograd through the torch backend's functions agrees with the numpy tape gradient within 1e-9, in both modes."""

import numpy as np
import pytest

import f2common as common

CASES = common.GRAD_CASES

_TOPK_X = (np.random.RandomState(4).permutation(18) * 0.3 - 1.).reshape(3, 6)


def _topk(B, v):
    return B.take_along_axis(v, B.argsort(v, axis = -1, descending = True)[:, :2], axis = -1)


EXTRA = [('topk-argsort-take', 'take_along_axis', _TOPK_X, _topk)]
ALL   = [(c[0], c[1], c[2], c[3]) for c in CASES] + EXTRA


def numpy_tape_gradient(call, x, R):
    from ztlearn import autodiff
    B = common.setup('numpy', 'auto', 'float64')
    return autodiff.gradient(lambda v: B.sum(call(B, v) * R))(x.copy())


def torch_autograd_gradient(call, x, R, mode):
    import torch
    B  = common.setup('torch', mode, 'float64')
    xt = torch.from_numpy(x.copy()).requires_grad_(True)
    out  = call(B, xt)
    loss = B.sum(out * torch.from_numpy(np.asarray(R, dtype = np.float64)))
    grad, = torch.autograd.grad(loss, xt)
    return common.to_np(grad)


@pytest.mark.parametrize('mode', ['manual', 'auto'])
@pytest.mark.parametrize('cid, fname, x, call', ALL, ids = [c[0] for c in ALL])
def test_ac11_torch_autograd_agrees_with_the_numpy_tape(cid, fname, x, call, mode):
    """AC-11: with torch active (manual and auto), the gradient of sum(f(x) * R) through torch.autograd equals the numpy tape gradient within 1e-9."""
    pytest.importorskip('torch')
    B = common.setup('numpy', 'auto', 'float64')
    R = np.random.RandomState(11).uniform(-1., 1., np.shape(call(B, x.copy())))
    expected = numpy_tape_gradient(call, x, R)
    got = torch_autograd_gradient(call, x, R, mode)
    assert got.shape == expected.shape
    assert np.allclose(got, expected, rtol = 0.0, atol = 1e-9), 'max abs diff {:.3g}'.format(float(np.max(np.abs(got - expected))) if got.size else 0.)
