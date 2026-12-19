# -*- coding: utf-8 -*-
"""FEAT-016 AC-06: masked_scce. Values (loss = -1/N sum over the positions with label >= 0 of log p[y]; derivative (softmax - onehot) / N there and exactly 0 at
ignored positions; accuracy over the real positions, 0.0 when there is none) against the independent numpy computation of f16common for (N, C) and (N, T, C)
logits; equal to scce when no label is -1; an all-ignored batch gives loss 0.0, gradient all zeros, accuracy 0.0; label errors (a label below -1 or at or above
C raise IndexError, wrong shapes ValueError); it works through Trainer (labels converted to int64) and is differentiable in auto mode."""

import numpy as np
import pytest

import f16common as common

RNG = np.random.RandomState(8)
CASES = {
    'flat'      : (RNG.normal(0, 2, (6, 5)),    np.array([0, -1, 4, 2, -1, 3])),
    'sequence'  : (RNG.normal(0, 2, (3, 4, 5)), np.array([[1, 2, -1, -1], [0, 4, 3, -1], [-1, -1, -1, -1]])),
    'none_ign'  : (RNG.normal(0, 2, (3, 4, 5)), np.array([[1, 2, 0, 4], [0, 4, 3, 1], [2, 2, 2, 2]])),
}


def objective(name = 'masked_scce'):
    from ztlearn.objectives import ObjectiveFunction
    return ObjectiveFunction(name)


@pytest.mark.parametrize('name', ['masked_scce', 'masked_sparse_categorical_crossentropy'])
@pytest.mark.parametrize('case', sorted(CASES))
def test_ac06_loss_derivative_and_accuracy_equal_the_numpy_computation(case, name):
    """AC-06: forward (the loss), backward (the derivative) and accuracy equal the numpy formulas within 1e-12 for (N, C) and (N, T, C) logits."""
    common.setup('numpy', 'manual', 'float64')
    logits, labels = CASES[case]
    loss, grad, acc = common.masked_loss_np(logits, labels)
    obj = objective(name)
    assert abs(float(common.to_np(obj.forward(common.arr(logits), common.ints(labels)))) - loss) <= 1e-12
    common.assert_close(obj.backward(common.arr(logits), common.ints(labels)), grad, 1e-12, 'derivative')
    assert abs(float(common.to_np(obj.accuracy(common.arr(logits), common.ints(labels)))) - acc) <= 1e-12


@pytest.mark.parametrize('case', sorted(CASES))
def test_ac06_ignored_positions_give_exactly_zero_gradient_and_do_not_depend_on_their_logits(case):
    """AC-06: the derivative is exactly 0.0 at every position with label -1 (all C entries), and changing the logits at ignored positions changes neither the
    loss nor the accuracy."""
    common.setup('numpy', 'manual', 'float64')
    logits, labels = CASES[case]
    obj  = objective()
    grad = common.to_np(obj.backward(common.arr(logits), common.ints(labels)))
    assert np.all(grad[labels == -1] == 0.0)
    moved = logits.copy()
    moved[labels == -1] += 50.0
    assert float(common.to_np(obj.forward(common.arr(moved), common.ints(labels)))) == float(common.to_np(obj.forward(common.arr(logits), common.ints(labels))))
    assert float(common.to_np(obj.accuracy(common.arr(moved), common.ints(labels)))) == float(common.to_np(obj.accuracy(common.arr(logits), common.ints(labels))))


@pytest.mark.parametrize('case', ['none_ign'])
def test_ac06_with_no_label_minus_one_it_equals_scce(case):
    """AC-06 / section 5: loss, derivative and accuracy equal those of scce when no label is -1 (within 1e-12)."""
    common.setup('numpy', 'manual', 'float64')
    logits, labels = CASES[case]
    a, b = objective('masked_scce'), objective('scce')
    assert abs(float(common.to_np(a.forward(common.arr(logits), common.ints(labels)))) - float(common.to_np(b.forward(common.arr(logits), common.ints(labels))))) <= 1e-12
    common.assert_close(a.backward(common.arr(logits), common.ints(labels)), common.to_np(b.backward(common.arr(logits), common.ints(labels))), 1e-12, 'derivative')
    assert float(common.to_np(a.accuracy(common.arr(logits), common.ints(labels)))) == float(common.to_np(b.accuracy(common.arr(logits), common.ints(labels))))


def test_ac06_a_batch_with_every_label_ignored_gives_zero_loss_zero_gradient_and_zero_accuracy():
    """AC-06 / section 8: every label -1: loss 0.0, a gradient of all zeros of the logits' shape, accuracy 0.0 (no division by zero, no nan)."""
    common.setup('numpy', 'manual', 'float64')
    logits, labels = CASES['sequence'][0], -np.ones((3, 4), dtype = np.int64)
    obj = objective()
    assert float(common.to_np(obj.forward(common.arr(logits), common.ints(labels)))) == 0.0
    grad = common.to_np(obj.backward(common.arr(logits), common.ints(labels)))
    assert grad.shape == logits.shape and np.all(grad == 0.0)
    assert float(common.to_np(obj.accuracy(common.arr(logits), common.ints(labels)))) == 0.0


@pytest.mark.parametrize('labels, error', [(np.array([0, -2, 1, 1, 1, 1]), IndexError), (np.array([0, 5, 1, 1, 1, 1]), IndexError), (np.array([0, 1, 1]), ValueError),
                                           (np.zeros((6, 1), dtype = np.int64), ValueError)])
def test_ac06_label_errors(labels, error):
    """AC-06 / section 9: a label below -1 or at or above C raises IndexError; labels of the wrong shape raise ValueError; logits that are not 2-D or 3-D raise
    ValueError (all in forward, backward and accuracy)."""
    common.setup('numpy', 'manual', 'float64')
    logits = CASES['flat'][0]
    obj = objective()
    for call in (obj.forward, obj.backward, obj.accuracy):
        with pytest.raises(error):
            call(common.arr(logits), common.ints(labels))
    with pytest.raises(ValueError):
        obj.forward(common.arr(np.zeros(5)), common.ints([0]))


def test_ac06_it_works_through_trainer_and_converts_the_labels_to_int64():
    """AC-06: a Dense model compiled with the loss trains with Trainer.fit on float labels containing -1 (Trainer converts them to int64, objective.label_dtype),
    the loss decreases, and train_on_batch on labels that are all -1 returns loss 0.0 and leaves every parameter unchanged. The all-ignored step is
    done on a freshly built and compiled model with plain sgd (no earlier step): Adam's moment estimates would move the parameters on a zero gradient."""
    from ztlearn.dl.layers import Dense
    from ztlearn.dl.models import Sequential
    from ztlearn.optimizers import register_opt
    common.setup('numpy', 'manual', 'float32')
    rng   = np.random.RandomState(1)
    x     = rng.normal(0, 1, (40, 6)).astype(np.float32)
    y     = (x[:, 0] > 0).astype(np.float64)
    y[::5] = -1.0
    model = Sequential(init_method = 'glorot_uniform')
    model.add(Dense(2, input_shape = (6,)))
    model.compile(loss = 'masked_scce', optimizer = register_opt(optimizer_name = 'adam', lr = 0.05))
    assert model.objective.label_dtype == 'int64'
    stats = model.fit(x, y, batch_size = 10, epochs = 8, log = False)
    assert stats['train_loss'][-1] < stats['train_loss'][0]
    fresh = Sequential(init_method = 'glorot_uniform')
    fresh.add(Dense(2, input_shape = (6,)))
    fresh.compile(loss = 'masked_scce', optimizer = 'sgd')
    before = {p.name: common.to_np(p.value) for p in fresh.parameters()}
    loss, _ = fresh.train_on_batch(x[:10], -np.ones(10), 0, 1, 10)
    assert loss == 0.0
    assert all(np.array_equal(before[p.name], common.to_np(p.value)) for p in fresh.parameters())


def test_ac06_it_is_differentiable_in_auto_mode():
    """AC-06: in auto mode a Dense model with the loss gives the same loss and gradients as in manual mode within 1e-10, with labels that include -1; no
    hand-written derivative is needed (the tape differentiates loss)."""
    from ztlearn.dl.layers import Dense
    from ztlearn.dl.models import Sequential
    results = {}
    x = np.random.RandomState(1).normal(0, 1, (8, 5))
    y = np.array([0, 2, -1, 1, -1, 2, 0, 1])
    for mode in ('manual', 'auto'):
        common.setup('numpy', mode, 'float64')
        model = Sequential(init_method = 'glorot_uniform')
        model.add(Dense(3, input_shape = (5,)))
        model.compile(loss = 'masked_scce', optimizer = 'sgd')
        common.seed_random(model)
        results[mode] = common.int_grads(model, x, y)
    assert abs(results['manual'][0] - results['auto'][0]) <= 1e-10
    for k, v in results['manual'][1].items():
        common.assert_close(results['auto'][1][k], v, 1e-10, k)
    assert results['manual'][0] > 0.0 and sorted(results['manual'][1]) == sorted(results['auto'][1])
