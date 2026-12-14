# -*- coding: utf-8 -*-
"""FEAT-004 control tests of the reference helpers (they need no library code): the Python-loop references reproduce the values of
section 5 of the specification, agree with finite differences of themselves, and are exact at +-1000. A wrong reference would make
every other test wrong, so these run first in spirit; they must pass now."""

import math

import numpy as np
import pytest

import f4common as common


def test_ac02_reference_reproduces_the_section_5_values():
    """AC-02 (control): ref_loss gives ln 2, 0.40760596444438 (14 places), 2 ln 2 and 1000.0 for the section 5 examples; ref_grad and ref_accuracy give the listed values."""
    assert abs(common.ref_loss([[0., 0.]], [0]) - 0.6931471805599453) < 1e-15
    assert abs(common.ref_loss([[1., 2., 3.]], [2]) - 0.40760596444438) < 1e-13
    assert abs(common.ref_loss([[[0., 0.], [0., 0.]]], [[0, 1]]) - 1.3862943611198906) < 1e-15
    assert common.ref_loss([[1000., 0.]], [1]) == 1000.0
    g = common.ref_grad([[1., 2., 3.]], [2])
    assert np.allclose(g, [[0.09003057, 0.24472847, -0.33475904]], atol = 1e-8)
    assert common.ref_accuracy([[1., 3.], [2., 0.]], [1, 1]) == 0.5


def test_ac04_reference_derivative_agrees_with_finite_differences_of_the_reference_loss():
    """AC-04 (control): ref_grad equals central differences of ref_loss within 1e-7, 2-D and 3-D, and each row sums to 0."""
    for z, y in [common.loss_cases()[0][1:], common.loss_cases()[11][1:]]:
        num = common.fd_grad(lambda p: common.ref_loss(p, y), z)
        ref = common.ref_grad(z, y)
        assert ref.shape == z.shape
        assert np.allclose(ref, num, atol = 1e-7), np.max(np.abs(ref - num))
        assert np.max(np.abs(ref.sum(axis = -1))) < 1e-15


def test_ac03_reference_is_exact_at_plus_minus_1000():
    """AC-03 (control): the reference stays finite and exact for logits +-1000: label at the smallest logit gives 1000 + ln 2 for [-1000, 0, 0] (lse = ln 2); all equal gives ln C."""
    assert abs(common.ref_loss([[-1000., 0., 0.]], [0]) - (1000.0 + math.log(2.0))) < 1e-12
    assert abs(common.ref_loss([[1000.] * 4], [1]) - math.log(4.0)) < 1e-12
    assert abs(common.ref_loss([[-1000.] * 4], [3]) - math.log(4.0)) < 1e-12
    g = common.ref_grad([[1000., -1000., 1000.]], [1])
    assert np.allclose(g, [[0.5, -1.0, 0.5]], atol = 1e-15)


def test_ac09_reference_accuracy_resolves_ties_to_the_first_maximum():
    """AC-09 (control): ties go to the lowest index."""
    assert common.ref_accuracy([[2., 2., 1.]], [0]) == 1.0
    assert common.ref_accuracy([[2., 2., 1.]], [1]) == 0.0
    assert common.ref_accuracy([[[0., 0.], [0., 1.]]], [[0, 1]]) == 1.0


def test_ac02_the_cases_are_valid():
    """AC-02 (control): every case has labels in [0, C) of the shape of the logits without the last axis; ids are unique; every label form can be made."""
    ids = [c[0] for c in common.LOSS_CASES]
    assert len(ids) == len(set(ids)) >= 18
    for cid, z, y in common.LOSS_CASES:
        assert y.shape == z.shape[:-1], cid
        assert y.min() >= 0 and y.max() < z.shape[-1], cid
        forms = common.label_variants(y)
        assert {'int32', 'int64', 'float32', 'float64', 'list'} <= set(forms), cid
        for form, lab in forms.items():
            assert np.array_equal(np.asarray(lab).astype(np.int64), y), (cid, form)
