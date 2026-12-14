# -*- coding: utf-8 -*-
"""FEAT-004 AC-09: accuracy."""

import numpy as np
import pytest

import f4common as common

def mixed_cases():
    """ logits with labels that are right at some positions and wrong at others """
    out = []
    for cid, shape, seed in [('mixed-2d', (9, 5), 501), ('mixed-3d', (3, 4, 5), 502)]:
        rng = np.random.RandomState(seed)
        z   = rng.randn(*shape)
        y   = np.argmax(z, axis = -1)
        wrong = rng.rand(*y.shape) < 0.4
        y   = np.where(wrong, (y + 1) % shape[-1], y).astype(np.int64)
        out.append((cid, z, y))
    return out


MIXED = mixed_cases()

ACC_CASES = MIXED + [c for c in common.LOSS_CASES if c[0] in ('random-2d', 'equal-2d', 'label-at-smallest', 'c1', 'c2', 'c1000', 'batch1', 'same-class', 'every-class',
                                                      'random-3d', 't1-3d', 'equal-3d', 'c1-3d', 'label-at-smallest-3d', 'batch1-3d')]


def accuracy(backend_name, dtype, z, y):
    common.setup(backend_name, 'manual', dtype)
    return common.scalar(common.objective().accuracy(common.logits_in(z, dtype), common.native_labels(y)))


@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('case', ACC_CASES, ids = [c[0] for c in ACC_CASES])
def test_ac09_accuracy_equals_the_python_loop_count(case, backend_name, dtype):
    """AC-09: accuracy equals the Python-loop count of positions whose first largest logit is at the label (2-D and 3-D, both backends, both dtypes)."""
    cid, z, y = case
    common.need(backend_name)
    z = z.astype(dtype)
    assert abs(accuracy(backend_name, dtype, z, y) - common.ref_accuracy(z, y)) <= 1e-6, cid


def test_ac09_the_mixed_cases_have_both_correct_and_wrong_positions():
    """AC-09 (control): the mixed cases have an accuracy strictly between 0 and 1 (so a constant answer cannot pass)."""
    for cid, z, y in MIXED:
        assert 0.0 < common.ref_accuracy(z, y) < 1.0, cid


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('name', common.NEW_NAMES)
def test_ac09_the_value_of_section_5(name, backend_name):
    """AC-09 / section 5: accuracy([[1, 3], [2, 0]], [1, 1]) is 0.5."""
    common.need(backend_name)
    common.setup(backend_name, 'manual', 'float32')
    acc = common.objective(name).accuracy(common.logits_in([[1., 3.], [2., 0.]], 'float32'), common.native_labels(np.array([1, 1])))
    assert abs(common.scalar(acc) - 0.5) <= 1e-7


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac09_ties_resolve_as_argmax_does(backend_name):
    """AC-09: with equal largest logits the first one counts: [[2, 2, 1]] is right for label 0 and wrong for label 1; an all-equal row is right for label 0 only; for 3-D logits the same rule applies per position."""
    common.need(backend_name)
    z = [[2., 2., 1.]]
    assert accuracy(backend_name, 'float64', np.array(z), np.array([0])) == 1.0
    assert accuracy(backend_name, 'float64', np.array(z), np.array([1])) == 0.0
    assert accuracy(backend_name, 'float64', np.zeros((3, 4)), np.array([0, 0, 0])) == 1.0
    assert accuracy(backend_name, 'float64', np.zeros((3, 4)), np.array([1, 2, 3])) == 0.0
    z3 = np.array([[[1., 1.], [0., 1.], [3., 3.]]])
    assert abs(accuracy(backend_name, 'float64', z3, np.array([[0, 1, 1]])) - 2.0 / 3.0) <= 1e-12


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('form', common.LABEL_FORMS)
def test_ac09_every_label_form_is_accepted(backend_name, form):
    """AC-09 / FR-06: accuracy with each label form gives the reference."""
    common.need(backend_name)
    for cid, z, y in [c for c in common.LOSS_CASES if c[0] in ('random-2d', 'random-3d')]:
        labels = common.label_variants(y)[form]
        assert abs(accuracy(backend_name, 'float64', z, labels) - common.ref_accuracy(z, y)) <= 1e-12, (cid, form)


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac09_the_engines_return_python_floats(backend_name, mode):
    """AC-09: the engine of each configuration returns the loss and the accuracy as Python floats (type float) for a model with this objective; the accuracy equals the Python-loop count of the model's own logits."""
    common.need(backend_name)
    common.setup(backend_name, mode, 'float64')
    model = common.dense_model(features = 4)
    rng = np.random.RandomState(9)
    x, y = rng.randn(10, 4), rng.randint(0, 3, 10)
    logits = common.to_np(model.predict(x))
    loss, acc, _ = common.engine_grads(model, x, y, 'int64')
    assert type(loss) is float and type(acc) is float
    assert abs(acc - common.ref_accuracy(logits, y)) <= 1e-12
    loss2, acc2 = model.test_on_batch(x, y)
    assert type(loss2) is float and type(acc2) is float
