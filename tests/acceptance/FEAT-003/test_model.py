# -*- coding: utf-8 -*-
"""FEAT-003 AC-10: the layers in models (names, training in four configurations, containers, freezing, save and load across backends).

Interpretation recorded for the specification: Dense works on flat (batch, features) arrays only (its kernel is built from
input_shape[0] and its backward transposes the whole input), so model A puts a Flatten after the Embedding; the 3-D use of both
layers inside a Residual is covered by model B, which has no Dense."""

import os

import numpy as np
import pytest

import f3common as common

VOCAB, LENGTH = 6, 4

NAMES_A = ['embedding_1/weights',
           'residual_1/layernormalization_1/gamma', 'residual_1/layernormalization_1/beta',
           'residual_1/dense_1/weights', 'residual_1/dense_1/bias',
           'residual_1/dense_2/weights', 'residual_1/dense_2/bias',
           'rmsnorm_1/gamma',
           'dense_1/weights', 'dense_1/bias']

NAMES_B = ['embedding_1/weights',
           'residual_1/layernormalization_1/gamma', 'residual_1/layernormalization_1/beta',
           'rmsnorm_1/gamma',
           'dense_1/weights', 'dense_1/bias']


def layers_a():
    from ztlearn.dl.layers import Embedding, Flatten, Residual, LayerNormalization, RMSNorm, Dense
    return [Embedding(VOCAB, 4, input_length = LENGTH),
            Flatten(),
            Residual(LayerNormalization(), Dense(16, activation = 'gelu'), Dense(16)),
            RMSNorm(),
            Dense(3, activation = 'softmax')]


def layers_b():
    from ztlearn.dl.layers import Embedding, Flatten, Residual, LayerNormalization, RMSNorm, Dense, Activation
    return [Embedding(VOCAB, 4, input_length = LENGTH),
            Residual(LayerNormalization(), Activation('silu')),
            RMSNorm(),
            Flatten(),
            Dense(3, activation = 'softmax')]


LAYERS = {'a': layers_a, 'b': layers_b}


def build(kind, weight_seed = 71):
    from ztlearn.dl.models import Sequential
    model = Sequential(init_method = 'he_uniform')
    for layer in LAYERS[kind]():
        model.add(layer)
    model.compile(loss = 'categorical_crossentropy', optimizer = common.optimizer(0.02))
    common.seed_params(model.parameters(), weight_seed, 0.5)
    return model


def task(n = 48, seed = 72):
    rng = np.random.RandomState(seed)
    x   = rng.randint(0, VOCAB, (n, LENGTH)).astype(np.float64)
    return x, np.eye(3)[(x[:, 0].astype(int)) % 3]


def train(model, x, y, count):
    return [model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = len(x)) for i in range(count)]


def find(model, name):
    for layer in model.all_layers():
        if layer.name == name:
            return layer
    raise AssertionError('no layer named {} in {}'.format(name, [l.name for l in model.all_layers()]))


@pytest.mark.parametrize('kind, names', [('a', NAMES_A), ('b', NAMES_B)])
def test_ac10_compiles_with_unique_parameter_names_of_the_expected_form(kind, names):
    """AC-10: the models compile; the parameters are named as listed (container children, class name in lower case) and are unique."""
    common.setup('numpy', 'manual', 'float32')
    model = build(kind)
    got = [p.name for p in model.parameters()]
    assert got == names
    assert len(set(got)) == len(got)


def test_ac10_all_layers_lists_the_nested_normalisation_layers():
    """AC-10: all_layers() of model A has the nested LayerNormalization and the top-level RMSNorm with the expected names."""
    common.setup('numpy', 'manual', 'float32')
    model = build('a')
    names = [(l.name, type(l).__name__) for l in model.all_layers()]
    assert ('residual_1/layernormalization_1', 'LayerNormalization') in names
    assert ('rmsnorm_1', 'RMSNorm') in names


@pytest.mark.parametrize('kind', ['a', 'b'])
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac10_training_lowers_the_loss_over_30_batches(backend_name, mode, kind):
    """AC-10: over 30 train_on_batch calls (adam) on a fixed 3-class task the loss is lower, in each of the four configurations, with finite losses and every parameter changed; float32 parameters stay float32."""
    common.need(backend_name)
    common.setup(backend_name, mode, 'float32')
    model = build(kind)
    x, y  = task()
    before_loss, _ = model.test_on_batch(x, y)
    before = common.param_values(model)
    stats  = train(model, x, y, 30)
    assert all(np.isfinite(l) for l, a in stats)
    after_loss, _ = model.test_on_batch(x, y)
    assert after_loss < before_loss, (before_loss, after_loss)
    after = common.param_values(model)
    assert list(after) == list(before)
    for n in after:
        assert after[n].dtype == np.float32, n
        assert not np.array_equal(after[n], before[n]), n + ' did not change'


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac10_a_frozen_normalisation_layer_keeps_its_values_while_the_others_train(backend_name, mode):
    """AC-10 / section 8: with the nested LayerNormalization and the RMSNorm frozen (trainable = False), 3 batches leave their gamma and beta bit-for-bit as they were, the other parameters change."""
    common.need(backend_name)
    common.setup(backend_name, mode, 'float64')
    model = build('a')
    frozen = [find(model, 'residual_1/layernormalization_1'), find(model, 'rmsnorm_1')]
    for layer in frozen:
        layer.trainable = False
    frozen_names = {p.name for layer in frozen for p in layer.parameters()}
    assert frozen_names == {'residual_1/layernormalization_1/gamma', 'residual_1/layernormalization_1/beta', 'rmsnorm_1/gamma'}
    x, y   = task()
    before = common.param_values(model)
    train(model, x, y, 3)
    after = common.param_values(model)
    for n in before:
        assert np.array_equal(after[n], before[n]) == (n in frozen_names), n


def test_ac10_the_model_trainable_setter_covers_the_nested_layers():
    """FR-06: Sequential.trainable = False freezes the nested LayerNormalization and the RMSNorm parameters (and True restores them)."""
    common.setup('numpy', 'manual', 'float32')
    model = build('a')
    model.trainable = False
    assert all(p.trainable is False for p in model.parameters())
    model.trainable = True
    assert all(p.trainable is True for p in model.parameters())


def read_file(path):
    with np.load(path, allow_pickle = False) as f:
        return {k: np.array(f[k]) for k in f.files}


@pytest.mark.parametrize('kind, names', [('a', NAMES_A), ('b', NAMES_B)])
def test_ac10_the_weight_file_has_the_parameter_names_and_nothing_else(tmp_path, kind, names):
    """AC-10 / section 5: save_weights writes the format key and one entry per parameter name (no buffers: neither layer has any)."""
    common.setup('numpy', 'manual', 'float64')
    model = build(kind)
    train(model, *task(), 2)
    arrays = read_file(model.save_weights(str(tmp_path / 'w')))
    assert sorted(arrays) == sorted(['__ztlearn__/format'] + names)
    for n, v in common.param_values(model).items():
        assert np.array_equal(arrays[n], v), n


@pytest.mark.parametrize('kind', ['a', 'b'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac10_load_into_a_fresh_model_gives_identical_predictions(tmp_path, backend_name, kind):
    """AC-10: after save_weights and load_weights into a fresh model (other weights) predictions are bit-for-bit identical."""
    common.need(backend_name)
    common.setup(backend_name, 'manual', 'float64')
    saved = build(kind, 71)
    x, y  = task()
    train(saved, x, y, 3)
    path  = saved.save_weights(str(tmp_path / 'w'))
    fresh = build(kind, 999)
    assert not np.array_equal(common.param_values(fresh)['rmsnorm_1/gamma'], common.param_values(saved)['rmsnorm_1/gamma'])
    fresh.load_weights(path)
    a, b = common.param_values(saved), common.param_values(fresh)
    for n in a:
        assert np.array_equal(a[n], b[n]), n
    assert np.array_equal(common.to_np(saved.predict(x)), common.to_np(fresh.predict(x)))


@pytest.mark.parametrize('kind', ['a', 'b'])
@pytest.mark.parametrize('src, dst', [('numpy', 'torch'), ('torch', 'numpy')])
def test_ac10_weight_files_load_across_backends(tmp_path, src, dst, kind):
    """AC-10: a weight file written on one backend loads on the other: the values are equal and the predictions agree within 1e-9 (float64)."""
    common.need('torch')
    common.setup(src, 'manual', 'float64')
    saved = build(kind, 71)
    x, y  = task()
    train(saved, x, y, 3)
    path  = saved.save_weights(str(tmp_path / 'w'))
    values, pred = common.param_values(saved), common.to_np(saved.predict(x))
    common.setup(dst, 'manual', 'float64')
    fresh = build(kind, 999)
    fresh.load_weights(path)
    got = common.param_values(fresh)
    for n in values:
        assert np.array_equal(got[n], values[n]), n
    common.assert_close(fresh.predict(x), pred, atol = 1e-9, label = 'predictions')


def test_ac10_stack_and_residual_with_the_layers_first_and_later():
    """AC-10 / section 8: LayerNormalization and RMSNorm as the first child of a Stack and of a Residual (with input_shape) and as later children: the forward values equal the composition of the references; the children are named <class>_<n>."""
    from ztlearn.dl.layers import Stack, Residual, LayerNormalization, RMSNorm
    common.setup('numpy', 'manual', 'float64')
    x = common.gaussian((3, 6), 81, 2.0)

    stack = Stack(LayerNormalization(), RMSNorm(), input_shape = (6,))
    stack.name = 's'
    stack.build()
    ones, zeros = np.ones(6), np.zeros(6)
    ref = common.ref_forward('rms', common.ref_forward('ln', x, ones, zeros, 1e-5), ones, zeros, 1e-6)
    common.assert_close(stack.forward(common.as_input(x), False), ref, atol = 1e-12, label = 'stack')
    assert [p.name for p in stack.parameters()] == ['s/layernormalization_1/gamma', 's/layernormalization_1/beta', 's/rmsnorm_1/gamma']

    residual = Residual(RMSNorm(), LayerNormalization(), input_shape = (6,))
    residual.name = 'r'
    residual.build()
    inner = common.ref_forward('ln', common.ref_forward('rms', x, ones, zeros, 1e-6), ones, zeros, 1e-5)
    common.assert_close(residual.forward(common.as_input(x), False), x + inner, atol = 1e-12, label = 'residual')
    assert [p.name for p in residual.parameters()] == ['r/rmsnorm_1/gamma', 'r/layernormalization_1/gamma', 'r/layernormalization_1/beta']


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac10_nested_gradients_agree_between_the_configurations(backend_name, mode):
    """AC-10: the parameter gradients of model B (3-D normalisation layers inside a Residual) in each configuration equal numpy manual's within 1e-8 (float64)."""
    common.need(backend_name)
    x, y = task(8)

    def grads(b, m):
        common.setup(b, m, 'float64')
        model = build('b')
        loss, g = common.engine_grads(model, x, y, model.objective)
        return loss, g

    loss_ref, ref = grads('numpy', 'manual')
    loss, got = grads(backend_name, mode)
    assert abs(loss - loss_ref) <= 1e-8
    assert sorted(got) == sorted(ref) == sorted(NAMES_B)
    for n in ref:
        common.assert_close(got[n], ref[n], atol = 1e-8, label = n)
