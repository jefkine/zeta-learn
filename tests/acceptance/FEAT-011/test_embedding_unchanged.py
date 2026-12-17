# -*- coding: utf-8 -*-
"""FEAT-011 AC-05: an Embedding that no TiedDense uses behaves exactly as before. Stored at commit c42e7ff (gen_stored.py): for a model
Embedding(7, 4, input_length = 5), Flatten, Dense(3) with every parameter set from the closed formula f11common.formula_values, the output of
the Embedding layer, the output of the model, the loss, every parameter gradient of one batch (numpy, float64), and the gradient that
Embedding.backward sets for a closed-formula incoming gradient together with the shape of what it returns. The gradients are compared in both
modes (manual from the hand-written backward, auto from the forward code) within 1e-12."""

import json
import os

import numpy as np
import pytest

import f11common as common

with open(os.path.join(common.HERE, 'embedding_c42e7ff.json')) as _f:
    STORED = json.load(_f)

ATOL = 1e-12


def build(mode):
    from ztlearn.dl.layers import Embedding, Flatten, Dense
    from ztlearn.dl.models import Sequential
    common.setup('numpy', mode, 'float64')
    model = Sequential()
    model.add(Embedding(common.V, common.D, input_length = common.T))
    model.add(Flatten())
    model.add(Dense(3))
    model.compile(loss = 'mean_squared_error', optimizer = common.optimizer())
    common.set_formula(model)
    return model


def test_ac05_the_stored_data_is_that_of_c42e7ff():
    """AC-05 (data): the stored record holds the tokens of the closed formula (3, 5), the three parameter names, an embedding output of shape
    (3, 5, 4), logits (3, 3), a finite loss, a gradient for each parameter and the layer gradient of shape (7, 4)."""
    assert np.array_equal(np.array(STORED['tokens']), common.small_tokens())
    assert STORED['names'] == ['embedding_1/weights', 'dense_1/weights', 'dense_1/bias']
    assert np.array(STORED['embedding_output']).shape == (3, 5, 4) and np.array(STORED['logits']).shape == (3, 3)
    assert np.isfinite(STORED['loss']) and sorted(STORED['grads']) == sorted(STORED['names'])
    assert np.array(STORED['layer_gradient']).shape == (7, 4) and STORED['layer_returned_shape'] == [3, 5]


def test_ac05_the_parameter_names_equal_the_stored_names():
    """AC-05: the model's parameter names, in order, equal those stored from c42e7ff: the Embedding's parameter is still embedding_1/weights
    and it is its only parameter."""
    model = build('manual')
    assert [p.name for p in model.parameters()] == STORED['names']
    assert [p.name for p in model.layers[0].parameters()] == ['embedding_1/weights']


@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_ac05_forward_values_equal_the_stored_values(mode):
    """AC-05: from formula-set weights the output of the Embedding layer and the output of the model equal the values stored from c42e7ff
    within 1e-12 (the layer output is also E[x], computed here)."""
    model = build(mode)
    x = np.array(STORED['tokens'], dtype = np.int64)
    emb_out = model.layers[0].forward(x, False)
    common.assert_close(emb_out, np.array(STORED['embedding_output']), ATOL, 'embedding output')
    common.assert_close(emb_out, common.to_np(model.layers[0].weights.value)[x], ATOL, 'E[x]')
    common.assert_close(model.forward(x, False), np.array(STORED['logits']), ATOL, 'logits')


@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_ac05_loss_and_every_gradient_equal_the_stored_values(mode):
    """AC-05: the loss of one batch and every parameter gradient (the embedding weights' included) of the engine of the active mode equal
    the values stored from c42e7ff within 1e-12, in manual and in auto mode."""
    model = build(mode)
    x, y  = np.array(STORED['tokens'], dtype = np.int64), np.array(STORED['targets'])
    loss, grads = common.engine_grads(model, x, y)
    assert abs(loss - STORED['loss']) <= ATOL, (loss, STORED['loss'])
    assert sorted(grads) == sorted(STORED['grads'])
    for name, want in STORED['grads'].items():
        common.assert_close(grads[name], np.array(want), ATOL, name)


def test_ac05_embedding_backward_sets_the_stored_gradient_and_returns_zeros():
    """AC-05: Embedding.backward on its own (no TiedDense anywhere) sets weights.grad to the stored gradient within 1e-12, returns an array
    of the shape of the inputs (3, 5) that holds only zeros, and leaves tied_gradient None."""
    model = build('manual')
    emb   = model.layers[0]
    x = np.array(STORED['tokens'], dtype = np.int64)
    emb.forward(x, True)
    back = common.to_np(emb.backward(common.arr(common.small_gradient(common.N, common.T, common.D))))
    common.assert_close(emb.weights.grad, np.array(STORED['layer_gradient']), ATOL, 'weights.grad')
    assert list(back.shape) == STORED['layer_returned_shape'] and np.all(back == 0.0) and STORED['layer_returned_abs_sum'] == 0.0
    assert emb.tied_gradient is None


def test_ac05_a_frozen_embedding_still_gets_no_gradient():
    """AC-05: with trainable = False Embedding.backward sets no gradient, as before."""
    model = build('manual')
    emb   = model.layers[0]
    emb.trainable = False
    emb.forward(np.array(STORED['tokens'], dtype = np.int64), True)
    emb.backward(common.arr(common.small_gradient(common.N, common.T, common.D)))
    assert emb.weights.grad is None


def test_ac05_weights_are_unchanged_by_forward_and_backward():
    """AC-05: neither forward nor backward writes the weights (backward only sets the gradient): the values after one pass equal the formula
    values."""
    model = build('manual')
    x, y  = np.array(STORED['tokens'], dtype = np.int64), np.array(STORED['targets'])
    common.engine_grads(model, x, y)
    for p in model.parameters():
        common.assert_close(p.value, common.formula_values(p.name, tuple(p.value.shape)), 0.0, p.name)
