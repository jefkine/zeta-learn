# -*- coding: utf-8 -*-

import numpy as np
import pytest

pytest.importorskip('torch')

from ztlearn import backend as B
from ztlearn.differentiation import get_engine
from ztlearn.dl.models import GPT

SIZES = dict(vocab_size = 7, max_length = 5, embedding_dim = 8, num_layers = 1, num_heads = 2)
X = np.array([[0, 1, 2, 3, 4], [4, 3, 2, 1, 0]])
Y = np.array([[1, 2, 3, 4, 5], [3, 2, 1, 0, 6]])


@pytest.fixture(autouse = True)
def restore():
    previous = (B.get_backend(), B.get_differentiation(), B.floatx())
    yield
    B.set_backend(previous[0])
    B.set_differentiation(previous[1])
    B.set_floatx(previous[2])


def gradients(backend, mode, state):
    B.set_backend(backend)
    B.set_differentiation(mode)
    B.set_floatx('float64')
    B.seed(5)
    model = GPT(tie_weights = True, **SIZES)
    model.compile(optimizer = 'sgd')
    if state is None:
        state = {p.name: B.to_numpy(p.value) for p in model.parameters()}
    for p in model.parameters():
        p.value = B.asarray(state[p.name], 'float64')
    engine = get_engine()
    try:
        engine.gradients(model, model.objective, B.asarray(X, 'float64'), B.asarray(Y, 'int64'))
        grads = {p.name: B.to_numpy(p.grad) for p in model.parameters()}
    finally:
        engine.release(model)
    return state, grads


def test_tied_gradients_agree_across_backends_and_modes():
    state, reference = gradients('numpy', 'manual', None)
    assert 'embedding_1/weights' in reference and not any('dense' in name for name in reference)
    for backend, mode in (('numpy', 'auto'), ('torch', 'manual'), ('torch', 'auto')):
        _, grads = gradients(backend, mode, state)
        assert list(grads) == list(reference)
        for name in reference:
            np.testing.assert_allclose(grads[name], reference[name], atol = 1e-8, err_msg = '{} {} {}'.format(backend, mode, name))
