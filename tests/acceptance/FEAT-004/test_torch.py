# -*- coding: utf-8 -*-
"""FEAT-004 AC-06: the torch backend gives numpy's results, the torch.autograd gradient equals backward, and the label forms are accepted."""

import numpy as np
import pytest

import f4common as common

CASES = [c for c in common.LOSS_CASES if c[0] in ('random-2d', 'equal-2d', 'label-at-smallest', 'c1', 'c2', 'batch1', 'same-class', 'every-class',
                                                  'random-3d', 't1-3d', 'equal-3d', 'label-at-smallest-3d', 'c1000')]
TOL = {'float64': 1e-12, 'float32': 1e-5}


def results(backend_name, dtype, z, y):
    common.setup(backend_name, 'manual', dtype)
    obj = common.objective()
    zz  = common.logits_in(z, dtype)
    yy  = common.native_labels(y)
    return obj.forward(zz, yy), obj.backward(zz, yy), obj.accuracy(zz, yy)


@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('case', CASES, ids = [c[0] for c in CASES])
def test_ac06_forward_backward_and_accuracy_equal_numpys(case, dtype):
    """AC-06: forward, backward and accuracy on torch equal the numpy backend's within 1e-12 (float64) / 1e-5 (float32), with the same dtype names and shapes; the array results are tensors."""
    import torch
    cid, z, y = case
    common.need('torch')
    z = z.astype(dtype)
    f_n, b_n, a_n = results('numpy', dtype, z, y)
    f_n, b_n, a_n = common.to_np(f_n), common.to_np(b_n), float(common.to_np(a_n))
    f_t, b_t, a_t = results('torch', dtype, z, y)
    assert isinstance(b_t, torch.Tensor), cid
    assert common.dtype_name(f_t) == f_n.dtype.name == dtype and common.dtype_name(b_t) == b_n.dtype.name == dtype
    assert abs(float(common.to_np(f_t)) - float(f_n)) <= TOL[dtype], cid
    common.assert_close(b_t, b_n, atol = TOL[dtype], label = cid)
    assert abs(float(common.to_np(a_t)) - a_n) <= 1e-6, cid
    assert abs(a_n - common.ref_accuracy(z, y)) <= 1e-6


GRAD_CASES = [c for c in CASES if c[0] in ('random-2d', 'random-3d', 'label-at-smallest', 'equal-2d', 'c2')]


@pytest.mark.parametrize('case', GRAD_CASES, ids = [c[0] for c in GRAD_CASES])
def test_ac06_the_autograd_gradient_equals_backward(case):
    """AC-06: the torch.autograd gradient of forward with respect to the logits equals backward within 1e-9 (float64), 2-D and 3-D, in torch's own gradient mode."""
    import torch
    cid, z, y = case
    common.need('torch')
    common.setup('torch', 'auto', 'float64')
    obj = common.objective()
    zt  = torch.tensor(np.array(z), dtype = torch.float64, requires_grad = True)
    yt  = common.native_labels(y)
    loss = obj.forward(zt, yt)
    (grad,) = torch.autograd.grad(loss, zt)
    common.setup('torch', 'manual', 'float64')
    manual = common.objective().backward(common.logits_in(z, 'float64'), yt)
    common.assert_close(grad, common.to_np(manual), atol = 1e-9, label = cid)
    common.assert_close(grad, common.ref_grad(z, y), atol = 1e-9, label = cid + ' reference')


@pytest.mark.parametrize('form', ['tensor-int64', 'tensor-int32', 'tensor-float32', 'tensor-float64', 'tensor-uint8', 'numpy-int64', 'numpy-int32', 'numpy-float64', 'list'])
def test_ac06_label_forms_are_accepted_on_torch(form):
    """AC-06: labels given as tensors (several dtypes), numpy arrays and lists are accepted by forward, backward and accuracy on torch and give the reference results (2-D and 3-D, float64)."""
    import torch
    common.need('torch')
    common.setup('torch', 'manual', 'float64')
    for cid, z, y in [c for c in common.LOSS_CASES if c[0] in ('random-2d', 'random-3d')]:
        kind, _, dt = form.partition('-')
        if form == 'list':
            labels = y.tolist()
        elif kind == 'tensor':
            labels = torch.tensor(y.astype(dt))
        else:
            labels = y.astype(dt)
        obj = common.objective()
        zz  = common.logits_in(z, 'float64')
        assert abs(common.scalar(obj.forward(zz, labels)) - common.ref_loss(z, y)) <= 1e-12, (cid, form)
        common.assert_close(obj.backward(zz, labels), common.ref_grad(z, y), atol = 1e-12, label = cid + form)
        assert abs(float(common.to_np(obj.accuracy(zz, labels))) - common.ref_accuracy(z, y)) <= 1e-12, (cid, form)


@pytest.mark.parametrize('dtype', common.DTYPES)
def test_ac06_large_logits_agree_between_the_backends(dtype):
    """AC-06 / AC-03: logits at +-1000 give numpy's loss and derivative on torch (relative 1e-9 float64 / 1e-6 float32), without non-finite values."""
    common.need('torch')
    for cid, z, y in common.big_cases():
        z = z.astype(dtype)
        f_n, b_n, _ = results('numpy', dtype, z, y)
        f_t, b_t, _ = results('torch', dtype, z, y)
        f_n, f_t = float(common.to_np(f_n)), float(common.to_np(f_t))
        assert np.isfinite(f_t)
        assert abs(f_n - f_t) <= (1e-9 if dtype == 'float64' else 1e-6) * max(1.0, abs(f_n)), cid
        common.assert_close(b_t, b_n, atol = TOL[dtype], label = cid)
