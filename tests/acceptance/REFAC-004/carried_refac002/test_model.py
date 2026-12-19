# -*- coding: utf-8 -*-
"""REFAC-002 acceptance tests: Sequential, Trainer, initializers, estimators (AC-19 .. AC-25, AC-30)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('refac002_helpers', str(HERE / 'helpers.py'))
H     = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)

import ztlearn

from ztlearn import backend as B
from ztlearn.dl.models import Sequential
from ztlearn.dl.layers import (Dense, Conv2D, BatchNormalization, Dropout, Flatten,
                               MaxPooling2D, Activation)
from ztlearn.optimizers import Adam, SGD, register_opt, OptimizationFunction
from ztlearn.initializers import InitializeWeights


def sgd(lr = 0.1):
    return register_opt(optimizer_name = 'sgd', lr = lr, decay_lr = False)


def adam(lr = 0.05):
    return register_opt(optimizer_name = 'adam', lr = lr, decay_lr = False)


def small_model(prefix = '', loss = 'mean_squared_error', optimizer = None, act = None, seed = 0):
    B.seed(seed)
    m = Sequential(init_method = 'he_uniform', layer_prefix = prefix)
    m.add(Dense(4, activation = act, input_shape = (3,)))
    m.add(Dense(2))
    if optimizer is not None:
        m.compile(loss = loss, optimizer = optimizer)
    return m


def data(n = 8, seed = 1):
    rng = np.random.RandomState(seed)
    return rng.randn(n, 3), rng.randn(n, 2)


def digits_cnn(prefix = ''):
    m = Sequential(init_method = 'he_uniform', layer_prefix = prefix)
    m.add(Conv2D(filters = 32, kernel_size = (3, 3), activation = 'relu', input_shape = (1, 8, 8), padding = 'same'))
    m.add(Dropout(0.25))
    m.add(BatchNormalization())
    m.add(Conv2D(filters = 64, kernel_size = (3, 3), activation = 'relu', padding = 'same'))
    m.add(MaxPooling2D(pool_size = (2, 2)))
    m.add(Dropout(0.25))
    m.add(BatchNormalization())
    m.add(Flatten())
    m.add(Dense(256, activation = 'relu'))
    m.add(Dropout(0.5))
    m.add(BatchNormalization())
    m.add(Dense(10, activation = 'softmax'))
    return m


# ------------------------------------------------------------------ AC-19

def test_ac19_layer_names_counted_per_class_including_activations():
    """AC-19: add names layers prefix + '<class>_<k>'; appended Activation layers are counted."""
    m = Sequential(init_method = 'he_uniform', layer_prefix = 'gen_')
    m.add(Dense(4, activation = 'relu', input_shape = (3,)))
    m.add(Dense(5, activation = 'tanh'))
    m.add(Dense(2))
    m.add(Activation('sigmoid'))
    assert [l.name for l in m.layers] == ['gen_dense_1', 'gen_activation_1', 'gen_dense_2',
                                          'gen_activation_2', 'gen_dense_3', 'gen_activation_3']


def test_ac19_names_without_prefix_and_parameters_in_layer_order():
    """AC-19: parameters() lists every layer's parameters in layer order."""
    m = small_model(act = 'relu')
    assert [l.name for l in m.layers] == ['dense_1', 'activation_1', 'dense_2']
    assert [p.name for p in m.parameters()] == ['dense_1/weights', 'dense_1/bias',
                                                'dense_2/weights', 'dense_2/bias']
    assert m.parameters()[0] is m.layers[0].weights
    assert m.layers[2].weights.value.shape == (4, 2)


def test_ac19_summary_prints_counts(capsys):
    """AC-19: summary prints per-layer and total parameter counts computed from the parameters."""
    m = small_model(act = 'relu')    # Dense 3->4: 16, Dense 4->2: 10, total 26
    m.summary('tiny')
    out = capsys.readouterr().out
    assert '16' in out and '10' in out and '26' in out


def test_ac19_digits_cnn_batchnorm_parameter_counts(capsys):
    """AC-19: the digits CNN has 64 and 128 parameters in its first two BatchNormalization layers."""
    m   = digits_cnn()
    bns = [l for l in m.layers if type(l).__name__ == 'BatchNormalization']
    assert [sum(p.value.size for p in l.parameters()) for l in bns] == [64, 128, 512]
    assert [l.name for l in bns] == ['batchnormalization_1', 'batchnormalization_2', 'batchnormalization_3']
    total = sum(p.value.size for p in m.parameters())
    m.summary('digits cnn')
    out = capsys.readouterr().out
    assert '64' in out and '128' in out and (str(total) in out or '{:,}'.format(total) in out)


# ------------------------------------------------------------------ AC-20

def test_ac20_compile_builds_objective_and_optimizer_once():
    """AC-20: consecutive train_on_batch calls use the same objective and optimizer objects."""
    m = small_model(optimizer = adam())
    obj, opt = m.objective, m.optimizer
    assert obj is not None and opt is not None
    x, y = data()
    m.train_on_batch(x, y)
    m.train_on_batch(x, y)
    assert m.objective is obj and m.optimizer is opt


def test_ac20_name_and_dict_give_distinct_instances():
    """AC-20: a registry name or one register_opt dict gives two models two instances."""
    spec = adam()
    a, b = small_model(optimizer = spec), small_model(optimizer = spec)
    assert a.optimizer is not b.optimizer and type(a.optimizer) is Adam
    c, d = small_model(optimizer = 'sgd'), small_model(optimizer = 'sgd')
    assert c.optimizer is not d.optimizer and type(c.optimizer) is SGD


def test_ac20_optimizer_instance_in_second_model_raises():
    """AC-20: one Optimizer instance passed to a second model raises ValueError."""
    inst = Adam(lr = 0.01)
    small_model(optimizer = inst)
    with pytest.raises(ValueError):
        small_model(optimizer = inst)


def test_ac20_recompiling_same_model_with_same_instance_keeps_state():
    """Section 8: compiling one model twice with the same instance is allowed and keeps its state."""
    inst = Adam(lr = 0.01)
    m    = small_model(optimizer = inst)
    m.compile(loss = 'mean_squared_error', optimizer = inst)
    assert m.optimizer is inst


def test_ac20_duplicate_parameter_names_raise_at_compile():
    """AC-20: duplicate parameter names raise ValueError naming the duplicates."""
    a, b = small_model(), small_model()
    stacked = Sequential()
    stacked.layers.extend(a.layers)
    stacked.layers.extend(b.layers)
    with pytest.raises(ValueError) as exc:
        stacked.compile(loss = 'mean_squared_error', optimizer = sgd())
    assert 'dense_1' in str(exc.value)


def test_ac20_train_on_batch_before_compile_raises_runtime_error():
    """AC-20: train_on_batch before compile raises RuntimeError."""
    m = small_model()
    x, y = data()
    with pytest.raises(RuntimeError):
        m.train_on_batch(x, y)


# ------------------------------------------------------------------ AC-21

def test_ac21_sgd_step_equals_hand_computed_update_and_clears_grads():
    """AC-21: one train_on_batch with sgd lr 0.1 and MSE equals w - lr * dL/dw of the mean loss."""
    m = Sequential(init_method = 'he_uniform')
    m.add(Dense(2, input_shape = (3,)))
    m.compile(loss = 'mean_squared_error', optimizer = sgd(0.1))
    layer = m.layers[0]
    x, t  = data(6, seed = 4)
    layer.bias.value[...] = np.array([[0.3, -0.2]])
    W, b  = layer.weights.value.copy(), layer.bias.value.copy()

    def loss(Wt, bt):
        return float(m.objective.forward(x.dot(Wt) + bt, t))

    Wp, bp = W.copy(), b.copy()
    gW = H.numeric_grad(lambda: loss(Wp, b), Wp, eps = 1e-4)
    gb = H.numeric_grad(lambda: loss(W, bp), bp, eps = 1e-4)

    m.train_on_batch(x, t)
    assert np.allclose(layer.weights.value, W - 0.1 * gW, rtol = 0, atol = 1e-9)
    assert np.allclose(layer.bias.value,    b - 0.1 * gb, rtol = 0, atol = 1e-9)
    assert all(p.grad is None for p in m.parameters())


def test_ac21_adam_state_kept_across_batches():
    """AC-21: after two batches with Adam the weights differ from two first steps from fresh state."""
    x, t = data(6, seed = 2)
    a = small_model(optimizer = adam(), seed = 5)
    b = small_model(optimizer = adam(), seed = 5)
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert np.array_equal(pa.value, pb.value)
    a.train_on_batch(x, t)
    b.train_on_batch(x, t)
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert np.allclose(pa.value, pb.value)           # identical first steps
    a.train_on_batch(x, t)                                # state kept
    b.compile(loss = 'mean_squared_error', optimizer = adam())   # fresh state
    b.train_on_batch(x, t)
    assert any(not np.allclose(pa.value, pb.value, rtol = 0, atol = 1e-9)
               for pa, pb in zip(a.parameters(), b.parameters()))
    assert all(p.grad is None for p in a.parameters())


# ------------------------------------------------------------------ AC-22

def test_ac22_model_trainable_flag_and_training():
    """AC-22: model.trainable False freezes every parameter; True restores training."""
    m = small_model(optimizer = sgd(), act = 'relu')
    x, t = data()
    m.trainable = False
    assert all(p.trainable is False for p in m.parameters())
    before = [p.value.copy() for p in m.parameters()]
    m.train_on_batch(x, t)
    assert all(np.array_equal(p.value, b) for p, b in zip(m.parameters(), before))
    m.trainable = True
    assert all(p.trainable is True for p in m.parameters())
    m.train_on_batch(x, t)
    assert any(not np.array_equal(p.value, b) for p, b in zip(m.parameters(), before))


def test_ac22_stacked_model_with_frozen_submodel():
    """AC-22: layers.extend of two prefixed sub-models compiles; a frozen part keeps its values."""
    B.seed(0)
    gen  = Sequential(init_method = 'he_uniform', layer_prefix = 'gen_')
    gen.add(Dense(4, activation = 'tanh', input_shape = (3,)))
    disc = Sequential(init_method = 'he_uniform', layer_prefix = 'disc_')
    disc.add(Dense(2, input_shape = (4,)))
    stacked = Sequential()
    stacked.layers.extend(gen.layers)
    stacked.layers.extend(disc.layers)
    stacked.compile(loss = 'mean_squared_error', optimizer = sgd())
    names = [p.name for p in stacked.parameters()]
    assert names == ['gen_dense_1/weights', 'gen_dense_1/bias', 'disc_dense_1/weights', 'disc_dense_1/bias']
    disc.trainable = False
    assert all(not p.trainable for p in disc.parameters()) and all(p.trainable for p in gen.parameters())
    g0 = [p.value.copy() for p in gen.parameters()]
    d0 = [p.value.copy() for p in disc.parameters()]
    x, t = data()
    stacked.train_on_batch(x, t)
    assert all(np.array_equal(p.value, v) for p, v in zip(disc.parameters(), d0))
    assert all(not np.array_equal(p.value, v) for p, v in zip(gen.parameters(), g0))
    stacked.trainable = False
    assert all(not p.trainable for p in stacked.parameters())


# ------------------------------------------------------------------ AC-23

def test_ac23_forward_alias_and_trainer_methods(capsys):
    """AC-23: forward and foward_pass agree; predict, evaluate, fit, test_on_batch keep their contracts."""
    m = Sequential(init_method = 'he_uniform')
    m.add(Dense(5, activation = 'relu', input_shape = (3,)))
    m.add(Dense(2, activation = 'softmax'))
    m.compile(loss = 'categorical_crossentropy', optimizer = adam(0.01))
    rng = np.random.RandomState(0)
    x   = rng.randn(16, 3)
    y   = np.eye(2)[rng.randint(0, 2, 16)]
    assert np.array_equal(m.forward(x), m.foward_pass(x))
    assert np.array_equal(m.forward(x, False), m.predict(x))
    assert m.predict(x).shape == (16, 2)
    loss, acc = m.test_on_batch(x, y)
    assert np.isfinite(loss) and np.isfinite(acc)
    stats = m.fit(x, y, batch_size = 8, epochs = 2, validation_data = (x, y), shuffle_data = True)
    assert set(stats) == {'train_loss', 'train_acc', 'valid_loss', 'valid_acc'}
    assert all(len(v) == 2 for v in stats.values())
    ev = m.evaluate(x, y, batch_size = 8)
    assert set(ev) == {'valid_batches', 'valid_loss', 'valid_acc'}
    assert ev['valid_batches'] == 2 and len(ev['valid_loss']) == 2
    out = m.train_on_batch(x, y, epoch_num = 1, batch_num = 1, batch_size = 16)
    assert len(out) == 2 and np.isfinite(out[0])


def test_ac23_backward_returns_input_gradient():
    """Section 4.7: model.backward runs every layer's backward in reverse and returns the input gradient."""
    m = small_model(optimizer = sgd())
    x, t = data()
    out = m.forward(x, True)
    dx  = m.backward(out - t)
    assert dx.shape == x.shape
    assert all(p.grad is not None for p in m.parameters())


def test_ac23_model_without_parameters_trains():
    """Section 8: a model with no parameters trains without error."""
    m = Sequential()
    m.add(Flatten(input_shape = (2, 2)))
    m.compile(loss = 'mean_squared_error', optimizer = sgd())
    x = np.random.RandomState(0).randn(4, 2, 2)
    m.train_on_batch(x, x.reshape(4, 4))


# ------------------------------------------------------------------ AC-24

@pytest.mark.parametrize('method', ['he_uniform', 'glorot_normal', 'random_normal'])
def test_ac24_seeded_builds_are_identical(method):
    """AC-24: np.random.seed(n) before building gives identical weights."""
    ws = []
    for _ in range(2):
        B.seed(123)
        d = Dense(3, input_shape = (4,))
        d.weight_initializer = method
        d.build()
        ws.append(d.weights.value.copy())
    assert np.array_equal(ws[0], ws[1])
    assert not np.all(ws[0] == 0)
    d2 = Dense(3, input_shape = (4,))
    d2.weight_initializer = method
    d2.build()
    assert not np.array_equal(ws[0], d2.weights.value)     # the generator moved on


def test_ac24_initialize_weights_has_no_random_seed_argument():
    """Section 4.8: initialize_weights(shape) loses its random_seed argument."""
    init = InitializeWeights('he_uniform')
    assert init.initialize_weights((2, 3)).shape == (2, 3)
    with pytest.raises(TypeError):
        init.initialize_weights((2, 3), random_seed = 1)


def test_ac24_library_does_not_reseed_global_generator():
    """AC-24: constructing and building layers does not reset the global generator."""
    np.random.seed(7)
    expected = np.random.rand()
    np.random.seed(7)
    d = Dense(3, input_shape = (4,)); d.weight_initializer = 'he_uniform'; d.build()
    np.random.seed(7)
    InitializeWeights('he_normal').initialize_weights((3, 3))
    np.random.seed(7)
    assert np.random.rand() == expected


# ------------------------------------------------------------------ AC-25

STATS_KEYS = {'train_loss', 'train_acc', 'valid_loss', 'valid_acc'}


def test_ac25_linear_regression_noiseless():
    """AC-25: linear regression on y = 2x + 1 reaches MSE < 1e-2 with Adam."""
    from ztlearn.ml.regression import LinearRegression
    B.seed(0)
    x = np.linspace(-1, 1, 40).reshape(-1, 1)
    y = 2 * x[:, 0] + 1
    model = LinearRegression(epochs = 400, optimizer = register_opt(optimizer_name = 'adam', lr = 0.1),
                             penalty_weight = 0)
    stats = model.fit(x, y)
    assert set(stats) == STATS_KEYS
    pred = model.predict(x)
    assert pred.shape == (40,)
    assert np.mean((pred - y) ** 2) < 1e-2


def test_ac25_other_regressions_and_perceptron_run():
    """AC-25: Logistic, Polynomial, ElasticNet regression and Perceptron fit/predict with Adam."""
    from ztlearn.ml.regression import LogisticRegression, PolynomialRegression, ElasticNetRegression
    from ztlearn.ml.classification import Perceptron
    B.seed(1)
    opt = register_opt(optimizer_name = 'adam', lr = 0.05)
    rng = np.random.RandomState(0)

    x = rng.randn(30, 1)
    y = 0.5 * x[:, 0] ** 2 + x[:, 0]
    for cls in (PolynomialRegression, ElasticNetRegression):
        model = cls(degree = 2, epochs = 30, optimizer = opt)
        stats = model.fit(x, y)
        assert set(stats) == STATS_KEYS
        assert model.predict(x).shape == (30,)

    xc = rng.randn(40, 2)
    yc = (xc[:, 0] + xc[:, 1] > 0).astype(float)
    lr = LogisticRegression(epochs = 30, optimizer = opt)
    assert set(lr.fit(xc, yc)) == STATS_KEYS
    assert lr.predict(xc).shape == (40,)

    yp = np.eye(2)[yc.astype(int)]
    per = Perceptron(epochs = 30, optimizer = opt)
    assert set(per.fit(xc, yp)) == STATS_KEYS
    assert per.predict(xc).shape == (40, 2)


@pytest.mark.parametrize('name', ['sgd', 'adam'])
def test_ac25_gboptimization_run_completes(name):
    """AC-25: GbOptimization.run completes for sgd and adam and leaves finite results."""
    from ztlearn.toolkit import GbOptimization
    B.seed(0)
    f  = lambda x: np.sum(x ** 2)
    df = lambda x: 2 * x
    opt = GbOptimization(optimizer = register_opt(optimizer_name = name, lr = 0.1), init_method = 'he_normal')
    opt.run(f, df, params = 2, epochs = 20)
    assert opt.weights.shape == (20, 1, 2)
    assert np.all(np.isfinite(opt.weights)) and np.all(np.isfinite(opt.fsolve))


# ------------------------------------------------------------------ AC-30

def test_ac30_version():
    """AC-30: the version is well formed (the string is the dotted VERSION, VERSION is three ints) and at least 2.0.0; the exact release is checked by REL-001."""
    # ztlearn.__version__ is the submodule ztlearn/__version__.py (spec gap: the string lives in it)
    from ztlearn.__version__ import VERSION, __version__ as version_string
    assert len(VERSION) == 3 and all(type(part) is int for part in VERSION)
    assert version_string == '.'.join(map(str, VERSION))
    assert tuple(VERSION) >= (2, 0, 0)
