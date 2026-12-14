# -*- coding: utf-8 -*-
"""FEAT-004 AC-04 (derivative, manual mode) and AC-05 (auto mode on numpy: the tape gradient of forward equals backward)."""

import numpy as np
import pytest

import f4common as common

SMALL = [c for c in common.LOSS_CASES if c[0] in ('random-2d', 'equal-2d', 'label-at-smallest', 'c2', 'batch1', 'same-class', 'random-3d', 't1-3d',
                                                  'equal-3d', 'label-at-smallest-3d', 'batch1-3d', 'one-large-label-elsewhere')]
SMALL_IDS = [c[0] for c in SMALL]


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('case', common.LOSS_CASES, ids = common.LOSS_CASE_IDS)
def test_ac04_backward_equals_the_reference_and_has_the_shape_and_dtype_of_the_logits(case, backend_name):
    """AC-04: backward (manual, float64) equals (softmax - onehot) / N from the Python-loop reference within 1e-12, has the shape and dtype of the logits, and each row (last axis) sums to 0 within 1e-12; 2-D and 3-D."""
    cid, z, y = case
    common.need(backend_name)
    common.setup(backend_name, 'manual', 'float64')
    g = common.objective().backward(common.logits_in(z, 'float64'), common.native_labels(y))
    assert common.dtype_name(g) == 'float64' and common.to_np(g).shape == z.shape
    common.assert_close(g, common.ref_grad(z, y), atol = 1e-12, label = cid)
    assert np.max(np.abs(common.to_np(g).sum(axis = -1))) <= 1e-12, cid


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('case', SMALL, ids = SMALL_IDS)
def test_ac04_backward_agrees_with_central_differences_of_forward(case, backend_name):
    """AC-04: backward equals central differences (h = 1e-6) of the library's forward within 1e-6, 2-D and 3-D."""
    cid, z, y = case
    common.need(backend_name)
    common.setup(backend_name, 'manual', 'float64')
    obj    = common.objective()
    labels = common.native_labels(y)
    num    = common.fd_grad(lambda p: common.scalar(obj.forward(common.logits_in(p, 'float64'), labels)), z)
    g      = obj.backward(common.logits_in(z, 'float64'), labels)
    common.assert_close(g, num, atol = 1e-6, label = cid)


@pytest.mark.parametrize('form', ['int32', 'uint8', 'float32', 'float64', 'list'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac04_backward_accepts_every_label_form(backend_name, form):
    """AC-04 / FR-06: backward with int32, uint8, float32, float64 labels and a list equals the reference (2-D and 3-D, float64)."""
    common.need(backend_name)
    common.setup(backend_name, 'manual', 'float64')
    for cid, z, y in [c for c in common.LOSS_CASES if c[0] in ('random-2d', 'random-3d')]:
        labels = common.label_variants(y)[form]
        g = common.objective().backward(common.logits_in(z, 'float64'), common.native_labels(labels))
        common.assert_close(g, common.ref_grad(z, y), atol = 1e-12, label = cid + form)


@pytest.mark.parametrize('name', common.NEW_NAMES)
def test_ac04_the_derivative_is_called_through_both_names_and_the_object_method(name):
    """AC-04 / section 4: ObjectiveFunction(name).backward and the class method derivative give the same array."""
    common.setup('numpy', 'manual', 'float64')
    cid, z, y = common.LOSS_CASES[0]
    obj = common.objective(name)
    a = common.to_np(obj.backward(common.logits_in(z, 'float64'), y))
    b = common.to_np(obj.objective_func.derivative(common.logits_in(z, 'float64'), y, 'float64'))
    assert np.array_equal(a, b)
    f = common.to_np(obj.objective_func.loss(common.logits_in(z, 'float64'), y, 'float64'))
    assert abs(float(f) - common.ref_loss(z, y)) <= 1e-12


# ------------------------------------------------------------------ AC-05

AUTO_CASES = [c for c in common.LOSS_CASES if c[0] in ('random-2d', 'equal-2d', 'c2', 'batch1', 'c1', 'random-3d', 't1-3d', 'equal-3d', 'label-at-smallest')]
AUTO_CASES += [c for c in common.big_cases() if c[0] in ('one-big-per-row', 'all-plus', 'mixed-signs', 'random-1000-smallest', 'random-1000-smallest-3d', 'mixed-3d')]


def tape_gradient(z, y):
    """ the gradient of mean(forward(z, y)) with respect to z from the tape (numpy backend, auto mode), as the TapeEngine takes it """
    from ztlearn import autodiff
    from ztlearn import backend as B
    obj = common.objective()
    xv  = autodiff.Variable(np.array(z, dtype = np.float64, copy = True))
    with autodiff.record([]):
        loss = B.mean(obj.forward(xv, np.array(y, dtype = np.int64, copy = True)))
    assert isinstance(loss, autodiff.Variable), 'the forward code was not traced'
    autodiff.backward(loss, [xv])
    return common.to_np(xv.grad)


@pytest.mark.parametrize('case', AUTO_CASES, ids = [c[0] for c in AUTO_CASES])
def test_ac05_tape_gradient_equals_backward(case):
    """AC-05: in auto mode on numpy the tape gradient of forward with respect to the logits equals backward (manual) within 1e-9, 2-D and 3-D, also with one logit at +-1000; both equal the reference."""
    cid, z, y = case
    common.setup('numpy', 'manual', 'float64')
    manual = common.to_np(common.objective().backward(common.logits_in(z, 'float64'), y))
    common.setup('numpy', 'auto', 'float64')
    auto = tape_gradient(z, y)
    assert auto.shape == z.shape and np.all(np.isfinite(auto)), cid
    common.assert_close(auto, manual, atol = 1e-9, label = cid + ' tape vs backward')
    common.assert_close(auto, common.ref_grad(z, y), atol = 1e-9, label = cid + ' tape vs reference')


def test_ac05_the_tape_gradient_does_not_call_the_hand_written_derivative(monkeypatch):
    """AC-05 / FR-03: with the derivative and backward of the objectives replaced by functions that raise, the tape still gives the gradient of the logits."""
    common.setup('numpy', 'auto', 'float64')
    cid, z, y = common.LOSS_CASES[0]
    common.forbid_manual_backward(monkeypatch)
    auto = tape_gradient(z, y)
    common.assert_close(auto, common.ref_grad(z, y), atol = 1e-9, label = cid)


def test_ac05_the_value_taken_out_for_safety_does_not_change_the_gradient():
    """AC-05 / section 6: adding a constant to every logit of a row changes neither the loss nor the tape gradient (the row maximum is no path of the gradient); checked with the constant 700."""
    common.setup('numpy', 'auto', 'float64')
    cid, z, y = common.LOSS_CASES[0]
    base    = tape_gradient(z, y)
    shifted = tape_gradient(z + 700.0, y)
    common.assert_close(shifted, base, atol = 1e-9, label = 'shifted')
    common.setup('numpy', 'manual', 'float64')
    obj = common.objective()
    a = common.scalar(obj.forward(common.logits_in(z, 'float64'), y))
    b = common.scalar(obj.forward(common.logits_in(z + 700.0, 'float64'), y))
    assert abs(a - b) <= 1e-9


def test_ac05_tied_maxima_do_not_split_the_gradient_wrongly():
    """AC-05: with equal logits (a tie for the row maximum) the tape gradient is still softmax - onehot (here 1/C - onehot), divided by N."""
    common.setup('numpy', 'auto', 'float64')
    z = np.full((2, 4), 5.0)
    y = np.array([1, 3])
    g = tape_gradient(z, y)
    expected = np.full((2, 4), 0.25)
    expected[0, 1] -= 1.0
    expected[1, 3] -= 1.0
    common.assert_close(g, expected / 2.0, atol = 1e-12)
