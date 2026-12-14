# -*- coding: utf-8 -*-
"""FEAT-004 AC-02 (loss values) and AC-03 (numerical safety). Expected values come from the Python-loop reference of f4common."""

import warnings

import numpy as np
import pytest

import f4common as common

TOL = {'float64': 1e-12, 'float32': 1e-5}


def run_forward(backend_name, dtype, z, labels, name = 'scce'):
    common.setup(backend_name, 'manual', dtype)
    return common.objective(name).forward(common.logits_in(z, dtype), common.native_labels(labels))


@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('case', common.LOSS_CASES, ids = common.LOSS_CASE_IDS)
def test_ac02_forward_equals_the_reference(case, backend_name, dtype):
    """AC-02: forward equals the Python-loop reference within 1e-12 (float64) and 1e-5 (float32), 2-D and 3-D, over the cases of section 8 (the logits are the dtype-rounded values)."""
    cid, z, y = case
    common.need(backend_name)
    z_rounded = z.astype(dtype)
    got = run_forward(backend_name, dtype, z_rounded, y.astype(np.int64))
    assert abs(common.scalar(got) - common.ref_loss(z_rounded, y)) <= TOL[dtype], cid


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('form', common.LABEL_FORMS)
@pytest.mark.parametrize('case', [c for c in common.LOSS_CASES if c[0] in ('random-2d', 'every-class', 'random-3d', 'label-at-smallest')],
                         ids = ['random-2d', 'label-at-smallest', 'every-class', 'random-3d'])
def test_ac02_every_label_form_gives_the_same_value(case, form, backend_name):
    """AC-02: int32, int64, uint8, float32 and float64 arrays holding whole numbers and Python lists give the reference value (float64), on both backends."""
    cid, z, y = case
    common.need(backend_name)
    labels = common.label_variants(y)[form]
    got = run_forward(backend_name, 'float64', z, labels)
    assert abs(common.scalar(got) - common.ref_loss(z, y)) <= 1e-12, (cid, form)


def test_ac02_the_label_forms_of_section_8_are_all_covered_by_the_cases():
    """AC-02 (control): the label-form test above has all six forms for the small cases (uint8 included)."""
    for cid, z, y in common.LOSS_CASES:
        if cid in ('random-2d', 'every-class', 'random-3d', 'label-at-smallest'):
            assert set(common.label_variants(y)) == set(common.LABEL_FORMS)


@pytest.mark.parametrize('name', common.NEW_NAMES)
def test_ac02_the_values_of_section_5(name):
    """AC-02 / section 5: forward([[0, 0]], [0]) = ln 2; forward([[1, 2, 3]], [2]) = 0.40760596444438 (14 places); the two-token sequence gives 2 ln 2; forward([[1000, 0]], [1]) = 1000.0 with no warning; backward([[1, 2, 3]], [2]) as listed."""
    common.setup('numpy', 'manual', 'float64')
    obj = common.objective(name)
    f   = lambda z, y: common.scalar(obj.forward(common.logits_in(z, 'float64'), np.array(y)))
    assert abs(f([[0., 0.]], [0]) - 0.6931471805599453) <= 1e-12
    assert abs(f([[1., 2., 3.]], [2]) - 0.40760596444438) <= 1e-13
    assert abs(f([[[0., 0.], [0., 0.]]], [[0, 1]]) - 1.3862943611198906) <= 1e-12
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert f([[1000., 0.]], [1]) == pytest.approx(1000.0, abs = 1e-9)
    g = common.to_np(obj.backward(common.logits_in([[1., 2., 3.]], 'float64'), np.array([2])))
    assert np.allclose(g, [[0.09003057, 0.24472847, -0.33475904]], atol = 1e-8)


@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_inputs_are_not_modified(backend_name, dtype):
    """AC-02: forward, backward and accuracy leave the logits and the labels (arrays of every dtype) bit-for-bit as they were."""
    common.need(backend_name)
    common.setup(backend_name, 'manual', dtype)
    for cid, z, y in [c for c in common.LOSS_CASES if c[0] in ('random-2d', 'random-3d')]:
        obj = common.objective()
        for form, lab in common.label_variants(y).items():
            logits = common.logits_in(z, dtype)
            labels = common.native_labels(lab)
            before_z = common.to_np(logits)
            before_y = None if isinstance(labels, list) else common.to_np(labels)
            obj.forward(logits, labels)
            obj.backward(logits, labels)
            obj.accuracy(logits, labels)
            assert np.array_equal(common.to_np(logits), before_z), (cid, form)
            if before_y is not None:
                after_y = common.to_np(labels)
                assert after_y.dtype == before_y.dtype and np.array_equal(after_y, before_y), (cid, form)
            else:
                assert lab == y.tolist()


@pytest.mark.parametrize('form', common.LABEL_FORMS)
@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_the_result_has_the_dtype_of_the_logits_for_every_label_dtype(backend_name, dtype, form):
    """AC-02 / section 3: forward is a float32 / float64 scalar of the dtype of the logits whatever the dtype of the labels (also when floatx is the other float type)."""
    common.need(backend_name)
    other = 'float32' if dtype == 'float64' else 'float64'
    common.setup(backend_name, 'manual', other)
    cid, z, y = [c for c in common.LOSS_CASES if c[0] == 'random-2d'][0]
    out = common.objective().forward(common.logits_in(z, dtype), common.native_labels(common.label_variants(y)[form]))
    assert common.dtype_name(out) == dtype


# ------------------------------------------------------------------ AC-03

BIG = common.big_cases()


@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('case', BIG, ids = [c[0] for c in BIG])
def test_ac03_loss_and_derivative_are_finite_warning_free_and_exact_for_logits_up_to_1000(case, backend_name, mode, dtype):
    """AC-03: for logits in [-1000, 1000] (including the label at the smallest logit) forward and backward are finite, raise no floating-point warning and no numpy error; the float64 loss is within 1e-9 relative of the exact value and the derivative within 1e-12; float32 within 1e-6 relative / 1e-5."""
    cid, z, y = case
    common.need(backend_name)
    common.setup(backend_name, mode, dtype)
    z_in = z.astype(dtype)
    obj  = common.objective()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with np.errstate(over = 'raise', invalid = 'raise', divide = 'raise'):
            loss = obj.forward(common.logits_in(z_in, dtype), common.native_labels(y))
            grad = obj.backward(common.logits_in(z_in, dtype), common.native_labels(y))
    loss = common.scalar(loss)
    ref  = common.ref_loss(z_in, y)
    assert np.isfinite(loss) and np.all(np.isfinite(common.to_np(grad))), cid
    if dtype == 'float64':
        assert abs(loss - ref) <= 1e-9 * max(1.0, abs(ref)), (cid, loss, ref)
        common.assert_close(grad, common.ref_grad(z_in, y), atol = 1e-12, label = cid)
    else:
        assert abs(loss - ref) <= 1e-6 * max(1.0, abs(ref)), (cid, loss, ref)
        common.assert_close(grad, common.ref_grad(z_in, y), atol = 1e-5, label = cid)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac03_the_label_at_the_smallest_logit_costs_the_gap(backend_name):
    """AC-03: [[-1000, 0, 0]] with label 0 gives 1000 + ln 2 and the derivative [-1, 0.5, 0.5] (float64)."""
    import math
    common.need(backend_name)
    common.setup(backend_name, 'manual', 'float64')
    obj = common.objective()
    z   = common.logits_in([[-1000., 0., 0.]], 'float64')
    y   = common.native_labels(np.array([0], dtype = np.int64))
    assert abs(common.scalar(obj.forward(z, y)) - (1000.0 + math.log(2.0))) <= 1e-9 * 1000
    common.assert_close(obj.backward(z, y), [[-1.0, 0.5, 0.5]], atol = 1e-12)


@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('shape', [(4, 1), (2, 3, 1)], ids = ['2d', '3d'])
def test_ac03_one_class_gives_zero_loss_and_zero_derivative(shape, backend_name, mode, dtype):
    """AC-03 / section 4: with C = 1 the loss is 0 and the derivative is 0 (also for a large logit), 2-D and 3-D."""
    common.need(backend_name)
    common.setup(backend_name, mode, dtype)
    obj = common.objective()
    for value in (0.0, 3.5, 1000.0, -1000.0):
        z = common.logits_in(np.full(shape, value), dtype)
        y = common.native_labels(np.zeros(shape[:-1], dtype = np.int64))
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            assert common.scalar(obj.forward(z, y)) == 0.0, value
            g = common.to_np(obj.backward(z, y))
        assert g.shape == shape and np.all(g == 0.0), value
