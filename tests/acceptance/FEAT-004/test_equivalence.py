# -*- coding: utf-8 -*-
"""FEAT-004 AC-07 (equivalence with categorical_crossentropy at the level of the objective) and AC-12 (at the level of a model)."""

import numpy as np
import pytest

import f4common as common


def uniform_case(shape, seed):
    rng = np.random.RandomState(seed)
    z   = rng.uniform(-5., 5., shape)
    y   = rng.randint(0, shape[-1], shape[:-1]).astype(np.int64)
    return z, y


UNIFORM = {'2d': uniform_case((6, 5), 401), '3d': uniform_case((3, 4, 5), 402), '2d-c2': uniform_case((5, 2), 403), '3d-batch1': uniform_case((1, 3, 4), 404)}


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('key', list(UNIFORM))
def test_ac07_forward_and_backward_equal_the_one_hot_route(key, backend_name):
    """AC-07: for logits in [-5, 5], forward(z, y) equals categorical_crossentropy on softmax(z) and the one-hot of y within 1e-9, and backward(z, y) equals that loss's derivative passed through the softmax activation's backward within 1e-9; 2-D and 3-D."""
    from ztlearn.activations import ActivationFunction
    common.need(backend_name)
    common.setup(backend_name, 'manual', 'float64')
    z, y   = UNIFORM[key]
    zz     = common.logits_in(z, 'float64')
    onehot = common.logits_in(np.eye(z.shape[-1])[y], 'float64')
    softmax, cce = ActivationFunction('softmax'), common.objective('categorical_crossentropy')
    probabilities = softmax.forward(zz)
    old_loss = common.scalar(cce.forward(probabilities, onehot))
    old_grad = softmax.backward(zz, cce.backward(probabilities, onehot))
    sparse   = common.objective('scce')
    assert abs(common.scalar(sparse.forward(zz, common.native_labels(y))) - old_loss) <= 1e-9
    common.assert_close(sparse.backward(zz, common.native_labels(y)), common.to_np(old_grad), atol = 1e-9, label = key)


@pytest.mark.parametrize('name', common.NEW_NAMES)
def test_ac07_the_sparse_loss_does_not_clip(name):
    """AC-07 / section 3: for logits in [-5, 5] the two losses agree, but for a logit gap of 60 (probability 1e-26, which categorical_crossentropy clips at 1e-15) the sparse loss is the exact 60 + ln(1 + e^-60) for a 2-class row."""
    import math
    common.setup('numpy', 'manual', 'float64')
    value = common.scalar(common.objective(name).forward(common.logits_in([[0., 60.]], 'float64'), np.array([0])))
    assert abs(value - (60.0 + math.log1p(math.exp(-60.0)))) <= 1e-12


# ------------------------------------------------------------------ AC-12

def build_pair(kind, classes = 3, opt = 'adam'):
    """ (sparse model, one-hot model) of the same architecture and the same weights """
    if kind == 'dense':
        sparse = common.dense_model(classes = classes, features = 5, loss = 'scce', opt = opt)
        onehot = common.dense_model(classes = classes, features = 5, loss = 'categorical_crossentropy', last_activation = 'softmax', opt = opt)
    else:
        sparse = common.sequence_model(vocab = classes, length = 4, loss = 'scce')
        onehot = common.sequence_model(vocab = classes, length = 4, loss = 'categorical_crossentropy', last_activation = 'softmax')
    names_a = [p.name for p in sparse.parameters()]
    names_b = [p.name for p in onehot.parameters()]
    assert names_a == names_b and len(names_a) > 0, (names_a, names_b)
    common.seed_params(sparse.parameters(), 71, 0.5)
    common.seed_params(onehot.parameters(), 71, 0.5)
    return sparse, onehot


def pair_data(kind, classes = 3, n = 7):
    rng = np.random.RandomState(72)
    if kind == 'dense':
        x = rng.randn(n, 5)
        y = rng.randint(0, classes, n)
    else:
        x = rng.randint(0, classes, (n, 4)).astype(np.float64)
        y = rng.randint(0, classes, (n, 4))
    return x, y.astype(np.int64), np.eye(classes)[y]


@pytest.mark.parametrize('kind', ['dense', 'sequence'])
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac12_same_loss_and_parameter_gradients_as_the_one_hot_route(backend_name, mode, kind):
    """AC-12: from the same weights, a model ending in Dense(C) with scce and integer labels and one ending in a softmax with categorical_crossentropy and one-hot labels give the same loss within 1e-9 and the same parameter gradients within 1e-8 (float64), in each of the four configurations (kind 'sequence': Embedding then LayerNormalization, then a softmax layer, 3-D)."""
    common.need(backend_name)
    common.setup(backend_name, mode, 'float64')
    sparse, onehot = build_pair(kind)
    x, y, y_onehot = pair_data(kind)
    loss_s, acc_s, grads_s = common.engine_grads(sparse, x, y, 'int64')
    loss_o, _, grads_o     = common.engine_grads(onehot, x, y_onehot)
    assert abs(loss_s - loss_o) <= 1e-9, (loss_s, loss_o)
    assert sorted(grads_s) == sorted(grads_o) and len(grads_s) == len(sparse.parameters())
    for name in grads_o:
        common.assert_close(grads_s[name], grads_o[name], atol = 1e-8, label = name)
    assert type(loss_s) is float and type(acc_s) is float


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac12_the_gradients_equal_the_reference_of_the_last_layer(backend_name, mode):
    """AC-12: for the Dense model the engine's loss equals the Python-loop reference loss of the model's own logits (float64, 1e-9), so the equivalence above is not two equal mistakes."""
    common.need(backend_name)
    common.setup(backend_name, mode, 'float64')
    sparse, _ = build_pair('dense')
    x, y, _   = pair_data('dense')
    logits    = common.to_np(sparse.predict(x))
    loss, _, _ = common.engine_grads(sparse, x, y, 'int64')
    assert logits.shape == (7, 3)
    assert abs(loss - common.ref_loss(logits, y)) <= 1e-9


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac12_a_train_on_batch_step_moves_the_two_routes_to_the_same_weights(backend_name, mode):
    """AC-12: after one train_on_batch with sgd on each model (same weights, same data) the parameters are equal within 1e-7 (float64)."""
    common.need(backend_name)
    common.setup(backend_name, mode, 'float64')
    sparse, onehot = build_pair('dense', opt = 'sgd')
    x, y, y_onehot = pair_data('dense')
    sparse.train_on_batch(x, y, epoch_num = 1, batch_num = 0, batch_size = len(x))
    onehot.train_on_batch(x, y_onehot, epoch_num = 1, batch_num = 0, batch_size = len(x))
    a, b = common.param_values(sparse), common.param_values(onehot)
    assert sorted(a) == sorted(b)
    for name in a:
        common.assert_close(a[name], b[name], atol = 1e-7, label = name)
