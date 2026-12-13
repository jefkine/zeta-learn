# -*- coding: utf-8 -*-
"""REFAC-008 AC-15 (training equivalence across numpy-manual, torch-manual, torch-auto), AC-16 (training on torch: seeding,
float types, frozen layers, results without graph) and AC-17 (numpy arrays as data, the estimators)."""

import numpy as np
import pytest

import t8common as common

KINDS      = common.MODEL_KINDS
NO_DROPOUT = {'mlp': {'dropout': False}, 'cnn': {'dropout': False}}


def optimizer_names():
    from ztlearn.optimizers import OptimizationFunction
    return sorted(OptimizationFunction._optimizers)


def run_config(backend, mode, kind, optimizer, arrays = None, count = 10):
    """ float64, no dropout, no shuffling: (initial arrays, parameters after 1 batch, losses of `count` batches) """
    from ztlearn import backend as B
    B.set_backend(backend)
    B.set_floatx('float64')
    common.set_mode(mode)
    B.seed(3)
    model   = common.make_model(kind, optimizer, **NO_DROPOUT.get(kind, {}))
    initial = common.param_list(model)
    if arrays is not None:
        common.set_params(model, arrays)
    losses = [common.train(model, kind, 0, 1)[0][0]]
    after1 = common.param_list(model)
    for i in range(1, count):
        losses.append(common.train(model, kind, i, 1)[0][0])
    return initial, after1, losses


CONFIGS = [(kind, 'adam') for kind in KINDS] + [('mlp', n) for n in optimizer_names() if n != 'adam']


@pytest.mark.parametrize('kind, optimizer', CONFIGS)
def test_ac15_training_equivalence_across_backends_and_modes(kind, optimizer):
    """AC-15: float64, no dropout, same weights copied from the numpy model, no shuffling: after one train_on_batch every
    parameter agrees between (numpy, manual), (torch, manual) and (torch, auto) within 1e-9 relative + 1e-9 absolute; after
    10 batches the losses agree within 1e-6 relative. For the MLP this holds for each optimizer."""
    initial, ref1, ref_losses = run_config('numpy', 'manual', kind, optimizer)
    for mode in ('manual', 'auto'):
        _, after1, losses = run_config('torch', mode, kind, optimizer, arrays = initial)
        assert len(after1) == len(ref1) and len(ref1) > 0
        for i, (g, e) in enumerate(zip(after1, ref1)):
            common.assert_close(g, e, rtol = 1e-9, atol = 1e-9, label = 'parameter {} ({})'.format(i, mode))
        assert len(losses) == 10
        assert np.allclose(losses, ref_losses, rtol = 1e-6, atol = 0), (mode, losses, ref_losses)
        assert all(type(l) is float for l in losses)


def test_ac15_guard_the_optimizer_registry_is_covered():
    """Guard: every optimizer of the registry is in the MLP configurations."""
    assert {o for k, o in CONFIGS if k == 'mlp'} == set(optimizer_names())


# ------------------------------------------------------------------ AC-16

def fit_losses(kind, mode, seed):
    from ztlearn import backend as B
    common.set_mode(mode)
    B.seed(seed)
    model = common.make_model(kind, dropout = True)
    x, y  = common.make_data(kind)
    B.seed(seed)
    stats = model.fit(x, y, batch_size = 4, epochs = 3, shuffle_data = True)
    return [float(v) for v in common.to_np(stats['train_loss'])], common.param_list(model)


@pytest.mark.parametrize('mode', ['manual', 'auto'])
@pytest.mark.parametrize('kind', ['mlp', 'cnn'])
def test_ac16_seeded_fit_with_dropout_and_shuffling_repeats(tb, kind, mode):
    """AC-16: on torch, with dropout and shuffling, two seeded fit runs give identical loss lists (and parameters) and another
    seed differs."""
    a, pa = fit_losses(kind, mode, 7)
    b, pb = fit_losses(kind, mode, 7)
    c, _  = fit_losses(kind, mode, 8)
    assert a == b and all(np.array_equal(x, y) for x, y in zip(pa, pb))
    assert a != c
    assert len(a) == 3 and all(np.isfinite(a))


@pytest.mark.parametrize('floatx', ['float32', 'float64'])
@pytest.mark.parametrize('mode', ['manual', 'auto'])
@pytest.mark.parametrize('kind', KINDS)
def test_ac16_dtype_and_python_floats_after_three_batches(tb, kind, mode, floatx):
    """AC-16: under float32 every parameter stays float32 after 3 batches of each model of M and under float64, float64 (both
    modes); loss and accuracy are Python floats; predict, test_on_batch and evaluate results carry no graph."""
    tb.set_floatx(floatx)
    common.set_mode(mode)
    tb.seed(3)
    model = common.make_model(kind)
    out   = common.train(model, kind, 0, 3)
    for p in model.parameters():
        assert common.is_tensor(p.value) and tb.dtype(p.value) == floatx, p.name
        assert not p.value.requires_grad
    for loss, acc in out:
        assert type(loss) is float and type(acc) is float and np.isfinite(loss)
    x, y = common.make_data(kind)
    pred = model.predict(x[:4])
    assert tb.dtype(pred) == floatx and not pred.requires_grad and pred.grad_fn is None
    loss, acc = model.test_on_batch(x[:4], y[:4])
    assert type(loss) is float and type(acc) is float
    stats = model.evaluate(x, y, batch_size = 8)
    assert all(type(v) is float for v in stats['valid_loss'])
    common.assert_graph_free(model)


@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_ac16_frozen_layers_stay_bit_for_bit_unchanged(tb, mode):
    """AC-16: frozen first layers keep their values bit-for-bit while the others change."""
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense
    from ztlearn.optimizers import register_opt
    tb.set_floatx('float64')
    common.set_mode(mode)
    tb.seed(3)
    model = Sequential(init_method = 'he_uniform')
    model.add(Dense(8, activation = 'relu', input_shape = (6,)))
    model.add(Dense(6, activation = 'relu'))
    model.add(Dense(3, activation = 'softmax'))
    model.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
    dense = [l for l in model.layers if type(l).__name__ == 'Dense']
    dense[0].trainable = False
    dense[1].trainable = False
    before = common.param_dict(model)
    common.train(model, 'mlp', 0, 3)
    after = common.param_dict(model)
    for layer in dense[:2]:
        for p in layer.parameters():
            assert np.array_equal(before[p.name], after[p.name]) and before[p.name].dtype == after[p.name].dtype
    for p in dense[2].parameters():
        assert not np.array_equal(before[p.name], after[p.name]), p.name


def stacked(mode):
    """ generator then frozen discriminator in one stacked model (the GAN pattern) """
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense
    from ztlearn.optimizers import register_opt
    from ztlearn import backend as B
    common.set_mode(mode)
    B.seed(8)
    generator     = Sequential(init_method = 'he_uniform', layer_prefix = 'g_')
    generator.add(Dense(8, activation = 'relu', input_shape = (6,)))
    generator.add(Dense(6, activation = 'tanh'))
    discriminator = Sequential(init_method = 'he_uniform', layer_prefix = 'd_')
    discriminator.add(Dense(8, activation = 'relu', input_shape = (6,)))
    discriminator.add(Dense(3, activation = 'softmax'))
    combined        = Sequential(init_method = 'he_uniform', layer_prefix = 's_')
    combined.layers = list(generator.layers) + list(discriminator.layers)
    discriminator.trainable = False
    combined.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
    return combined, generator, discriminator


@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_ac16_stacked_generator_and_frozen_discriminator_update_only_the_generator(tb, mode):
    """AC-16: the stacked model (generator then frozen discriminator) updates only the generator's parameters, on torch."""
    tb.set_floatx('float64')
    combined, generator, discriminator = stacked(mode)
    before = common.param_dict(combined)
    common.train(combined, 'mlp', 0, 3)
    after = common.param_dict(combined)
    assert len(list(discriminator.parameters())) > 0
    for p in discriminator.parameters():
        assert np.array_equal(before[p.name], after[p.name]), p.name
    for p in generator.parameters():
        assert not np.array_equal(before[p.name], after[p.name]), p.name


def test_ac16_stacked_model_gives_the_same_updates_in_both_torch_modes(tb):
    """AC-16: the generator's parameters after 3 batches agree between manual and auto mode within 1e-9 relative + 1e-9 absolute."""
    tb.set_floatx('float64')
    results = {}
    for mode in ('manual', 'auto'):
        combined, generator, _ = stacked(mode)
        common.train(combined, 'mlp', 0, 3)
        results[mode] = common.param_dict(generator)
    for name in results['manual']:
        common.assert_close(results['auto'][name], results['manual'][name], rtol = 1e-9, atol = 1e-9, label = name)


# ------------------------------------------------------------------ AC-17

@pytest.mark.parametrize('mode', ['manual', 'auto'])
@pytest.mark.parametrize('kind', KINDS)
def test_ac17_fit_evaluate_predict_with_numpy_arrays_on_torch(tb, kind, mode):
    """AC-17: on torch, with numpy arrays as data, fit, evaluate and predict work on each model of M (finite results, tensors for
    predict, floats for the statistics)."""
    common.set_mode(mode)
    tb.seed(3)
    model = common.make_model(kind)
    x, y  = common.make_data(kind)
    stats = model.fit(x, y, batch_size = 6, epochs = 2, shuffle_data = False, validation_data = (x[:6], y[:6]))
    train_loss = common.to_np(stats['train_loss'])
    assert train_loss.shape == (2,) and np.all(np.isfinite(train_loss))
    assert len(stats['valid_loss']) == 2 and np.all(np.isfinite(common.to_np(stats['valid_loss'])))
    ev = model.evaluate(x, y, batch_size = 8, shuffle_data = False)
    assert ev['valid_batches'] == 3 and all(np.isfinite(v) for v in ev['valid_loss'])
    pred = model.predict(x[:5])
    assert common.is_tensor(pred) and tb.shape(pred)[0] == 5 and np.all(np.isfinite(common.to_np(pred)))


def _regression_data():
    rng = np.random.RandomState(0)
    x   = rng.randn(40, 3)
    w   = np.array([1.5, -2.0, 0.5])
    return x, x @ w + 0.3 + 0.01 * rng.randn(40)


def _class_data():
    rng = np.random.RandomState(1)
    x   = rng.randn(40, 3)
    y   = (x @ np.array([1.0, -1.0, 0.5]) > 0).astype(np.float64)
    return x, y


def _estimator(kind):
    from ztlearn.optimizers import register_opt
    from ztlearn.ml.regression import LinearRegression, LogisticRegression
    from ztlearn.ml.classification import Perceptron
    opt = register_opt(optimizer_name = 'sgd', lr = 0.05)
    if kind == 'linear':
        return LinearRegression(epochs = 30, init_method = 'zeros', optimizer = opt), _regression_data()
    if kind == 'logistic':
        return LogisticRegression(epochs = 30, init_method = 'zeros', optimizer = opt), _class_data()
    x, y = _class_data()
    return Perceptron(epochs = 30, init_method = 'zeros', optimizer = opt, loss = 'binary_crossentropy'), (x, y.reshape(-1, 1))


def estimator_run(backend, kind):
    from ztlearn import backend as B
    B.set_backend(backend)
    B.set_floatx('float64')
    B.seed(1)
    est, (x, y) = _estimator(kind)
    stats = est.fit(x, y)
    return common.to_np(est.predict(x)), [float(v) for v in common.to_np(stats['train_loss'])]


@pytest.mark.parametrize('kind', ['linear', 'logistic', 'perceptron'])
def test_ac17_estimators_on_torch_agree_with_numpy_from_the_same_initial_weights(kind):
    """AC-17: LinearRegression, LogisticRegression and Perceptron fit and predict on torch give finite results that agree with the
    numpy backend's within 1e-6 relative from the same initial weights (the 'zeros' initializer), and the training loss falls."""
    ref_pred, ref_loss = estimator_run('numpy', kind)
    got_pred, got_loss = estimator_run('torch', kind)
    assert np.all(np.isfinite(got_pred)) and np.all(np.isfinite(got_loss))
    assert got_pred.shape == ref_pred.shape
    assert np.allclose(got_pred, ref_pred, rtol = 1e-6, atol = 1e-9)
    assert np.allclose(got_loss, ref_loss, rtol = 1e-6, atol = 1e-9)
    assert got_loss[-1] < got_loss[0]
