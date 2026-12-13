# -*- coding: utf-8 -*-
"""FEAT-001 AC-08: the trainable flag reaches every descendant layer and parameter, and a frozen container trains nothing."""

import numpy as np
import pytest

import f1common as common


def bn_stats(model):
    bn = common.find(model, 'residual_1/batchnormalization_1')
    return common.to_np(bn.running_mean), common.to_np(bn.running_var)


def prepared_m2(backend_name = 'numpy', mode = 'manual'):
    """ M2 after one training batch (so that the running statistics exist), with its data """
    common.setup(backend_name, mode, 'float64')
    model = common.build_model('m2')
    x, y  = common.model_data('m2', n = 6)
    common.train_steps(model, x, y, 1)
    return model, x, y


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac08_container_flag_reaches_every_descendant_and_parameter(backend_name):
    """AC-08: setting trainable = False on a container sets it on every descendant layer and every parameter below it; True sets it back."""
    common.need(backend_name)
    common.setup(backend_name)
    model = common.build_model('m1')
    outer = common.find(model, 'residual_2')
    outer.trainable = False
    for layer in outer.iter_layers():
        assert layer.trainable is False, layer.name
    assert all(p.trainable is False for p in outer.parameters()) and outer.parameters()
    assert common.find(model, 'residual_1').trainable is True
    assert all(p.trainable for p in common.find(model, 'residual_1').parameters())
    assert all(p.trainable for p in common.find(model, 'dense_1').parameters())
    outer.trainable = True
    assert all(l.trainable is True for l in outer.iter_layers()) and all(p.trainable is True for p in outer.parameters())


def test_ac08_model_flag_reaches_every_descendant_and_parameter():
    """AC-08: setting trainable = False on the model sets it on every layer of all_layers() and every parameter; True restores all of them."""
    common.setup()
    model = common.build_model('m2')
    model.trainable = False
    assert model.trainable is False
    assert all(l.trainable is False for l in model.all_layers())
    assert all(p.trainable is False for p in model.parameters())
    model.trainable = True
    assert all(l.trainable is True for l in model.all_layers())
    assert all(p.trainable is True for p in model.parameters())


@pytest.mark.parametrize('backend_name,mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac08_frozen_container_trains_nothing_below_it(backend_name, mode):
    """AC-08: after trainable = False on a Residual, a training batch changes no parameter below it and no BatchNormalization running statistic, while parameters outside it change."""
    common.need(backend_name)
    model, x, y = prepared_m2(backend_name, mode)
    res = common.find(model, 'residual_1')
    res.trainable = False
    before = common.param_values(model)
    mean_before, var_before = bn_stats(model)
    common.train_steps(model, x, y, 2, first_epoch = 2)
    after = common.param_values(model)
    mean_after, var_after = bn_stats(model)
    for p in res.parameters():
        assert np.array_equal(after[p.name], before[p.name]), p.name + ' changed'
    assert np.array_equal(mean_after, mean_before) and np.array_equal(var_after, var_before)
    assert not np.array_equal(after['conv2d_1/weights'], before['conv2d_1/weights'])
    assert not np.array_equal(after['dense_1/weights'], before['dense_1/weights'])


@pytest.mark.parametrize('backend_name,mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac08_frozen_model_trains_nothing(backend_name, mode):
    """AC-08: after trainable = False on the model, a training batch changes no parameter and no BatchNormalization running statistic."""
    common.need(backend_name)
    model, x, y = prepared_m2(backend_name, mode)
    model.trainable = False
    before = common.param_values(model)
    mean_before, var_before = bn_stats(model)
    common.train_steps(model, x, y, 2, first_epoch = 2)
    after = common.param_values(model)
    for name in before:
        assert np.array_equal(after[name], before[name]), name + ' changed'
    mean_after, var_after = bn_stats(model)
    assert np.array_equal(mean_after, mean_before) and np.array_equal(var_after, var_before)


@pytest.mark.parametrize('backend_name,mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac08_setting_true_restores_training(backend_name, mode):
    """AC-08 (section 8): freezing the model and unfreezing it restores training of every parameter and of the running statistics."""
    common.need(backend_name)
    model, x, y = prepared_m2(backend_name, mode)
    model.trainable = False
    common.train_steps(model, x, y, 1, first_epoch = 2)
    model.trainable = True
    before = common.param_values(model)
    mean_before, _ = bn_stats(model)
    common.train_steps(model, x, y, 1, first_epoch = 3)
    after = common.param_values(model)
    assert all(not np.array_equal(after[n], before[n]) for n in before)
    assert not np.array_equal(bn_stats(model)[0], mean_before)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac08_frozen_residual_returns_the_same_input_gradient_and_sets_no_grad(backend_name):
    """AC-08: a frozen Residual returns the same input gradient as a trainable one within 1e-12 and leaves every grad as None."""
    from ztlearn.dl.layers import Residual, Stack, Dense, Conv2D, Activation
    common.need(backend_name)
    common.setup(backend_name)
    factories = {
        'dense' : (lambda: Residual(Dense(8, activation = 'relu'), Stack(Dense(8, activation = 'tanh'), Dense(8))), (8,)),
        'conv'  : (lambda: Residual(Conv2D(2, kernel_size = (3, 3), padding = 'same'), Activation('tanh')), (2, 6, 6)),
    }
    for name, (factory, shape) in factories.items():
        trainable, frozen = factory(), factory()
        for layer in (trainable, frozen):
            layer.build(shape)
            common.seed_params(layer.parameters(), 61)
        frozen.trainable = False
        rng = np.random.RandomState(62)
        x   = common.as_input(rng.randn(3, *shape))
        g   = common.as_input(rng.randn(3, *tuple(trainable.output_shape)))
        trainable.forward(x, True)
        frozen.forward(x, True)
        want = trainable.backward(g)
        got  = frozen.backward(g)
        common.assert_close(got, want, 1e-12, 1e-12, name)
        assert all(p.grad is None for p in frozen.parameters()), name
        assert all(p.grad is not None for p in trainable.parameters()), name
