# -*- coding: utf-8 -*-
"""REFAC-004 slice 2: in-place optimizer step, decay built once, minibatches, num_batches, trainer floats."""

import inspect

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.parameter import Parameter
from ztlearn.optimizers import OptimizationFunction, Adam, SGD, register_opt
from ztlearn.decayers import DecayFunction
from ztlearn.utils import minibatches, num_batches
from ztlearn.dl.models import Sequential
from ztlearn.dl.layers import Dense


def reference(name, value, grads, lr, **h):
    """ textbook update rules written with plain numpy arithmetic (new arrays on every step) """
    v = value.copy(); m = np.zeros_like(v); u = np.zeros_like(v); c = np.zeros_like(v); d = np.zeros_like(v); vel = np.zeros_like(v)
    for t, g in enumerate(grads, 1):
        if name == 'sgd':
            v = v - lr * g
        elif name == 'sgd_momentum':
            vel = h['momentum'] * vel - lr * g; v = v + vel
        elif name == 'adam':
            m = .9 * m + .1 * g; u = .999 * u + .001 * g * g
            v = v - lr * (m / (1 - .9 ** t)) / (np.sqrt(u / (1 - .999 ** t)) + 1e-8)
        elif name == 'adamax':
            m = .9 * m + .1 * g; u = np.maximum(.999 * u, np.abs(g))
            v = v - lr / (1 - .9 ** t) * m / (u + 1e-8)
        elif name == 'adagrad':
            c = c + g * g; v = v - lr * g / (np.sqrt(c) + 1e-8)
        elif name == 'rmsprop':
            c = .9 * c + .1 * g * g; v = v - lr * g / (np.sqrt(c) + 1e-6)
        elif name == 'adadelta':
            c = .9 * c + .1 * g * g; up = np.sqrt(d + 1e-6) / np.sqrt(c + 1e-6) * g
            d = .9 * d + .1 * up * up; v = v - lr * up
        elif name == 'nestrov':
            vp = vel; vel = .9 * vp - lr * g; v = v - .9 * vp + 1.9 * vel
    return v


LR = {'sgd': 0.01, 'sgd_momentum': 0.01, 'adam': 0.001, 'adamax': 0.02, 'adagrad': 0.01, 'rmsprop': 0.001,
      'adadelta': 1.0, 'nestrov': 0.001}


@pytest.mark.parametrize('name', sorted(LR))
def test_step_matches_textbook_rule_over_four_steps(name):
    rng    = np.random.RandomState(0)
    value  = rng.randn(4, 3)
    grads  = [rng.randn(4, 3) for _ in range(4)]
    p      = Parameter(value.copy(), 'w')
    opt    = OptimizationFunction.resolve(name)
    for g in grads:
        p.grad = g.copy()
        opt.step([p], 0)
    h = {'momentum': 0.1 if name == 'sgd_momentum' else 0.9}
    np.testing.assert_allclose(p.value, reference(name, value, grads, LR[name], **h), rtol = 1e-12, atol = 1e-14)


@pytest.mark.parametrize('name', sorted(LR))
def test_step_writes_into_the_existing_value_array(name):
    p      = Parameter(B.asarray(np.ones((3, 2))), 'w')
    first  = p.value
    p.grad = B.asarray(np.full((3, 2), 0.5))
    OptimizationFunction.resolve(name).step([p], 0)
    assert p.value is first


def test_step_does_not_write_the_gradient():
    p      = Parameter(np.ones(3), 'w')
    p.grad = np.array([1., 2., 3.]); p.grad.flags.writeable = False
    Adam().step([p], 0)
    assert np.array_equal(p.grad, [1., 2., 3.])


def test_state_is_rebuilt_when_the_parameter_changes_shape():
    opt = Adam()
    p   = Parameter(B.asarray(np.ones(3)), 'w'); p.grad = B.asarray(np.ones(3))
    opt.step([p], 0)
    p.value = B.asarray(np.ones(5)); p.grad = B.asarray(np.ones(5))
    opt.step([p], 0)
    assert tuple(B.shape(p.value)) == (5,) and np.all(np.isfinite(B.to_numpy(p.value)))


def test_decay_object_is_built_once_and_rebuilt_on_a_changed_setting(monkeypatch):
    from ztlearn import optimizers
    built = []
    real  = optimizers.decayer
    monkeypatch.setattr(optimizers, 'decayer', lambda **kw: built.append(kw) or real(**kw))
    opt = OptimizationFunction.resolve(register_opt(optimizer_name = 'sgd', lr = 0.1, decay_rate = 0.5))
    lrs = [opt.get_learning_rate(e) for e in (2, 3, 4)]
    assert len(built) == 1
    assert lrs == pytest.approx([0.1 / (1 + 0.5 * e) for e in (2, 3, 4)])    # not compounded from call to call
    opt.decay_rate = 0.25
    opt.get_learning_rate(2)
    assert len(built) == 2


def test_decay_function_value_is_repeatable():
    d = DecayFunction(lr = 1.0, name = 'exponential', decay = 0.5, epoch = 3)
    assert d.value(2) == pytest.approx(0.25) and d.value(2) == pytest.approx(0.25)
    assert d.decompose == pytest.approx(0.125) and d.decompose == pytest.approx(0.125)


def test_backend_abs_into_and_maximum_into():
    out = B.empty((3,))
    assert B.abs_into(out, B.asarray(np.array([-1., 2., -3.]))) is out and B.tolist(out) == [1., 2., 3.]
    assert B.maximum_into(out, out, B.asarray(np.array([2., 1., 5.]))) is out and B.tolist(out) == [2., 2., 5.]


def data(n):
    return np.arange(n * 2, dtype = float).reshape(n, 2), np.arange(n, dtype = float)


def test_minibatches_is_a_lazy_generator_with_short_last_batch():
    x, y = data(10)
    gen  = minibatches(x, y, 4, False)
    assert inspect.isgenerator(gen)
    assert [len(b[0]) for b in gen] == [4, 4, 2]


def test_minibatches_shuffled_matches_one_backend_permutation():
    x, y = (B.asarray(a) for a in data(9))
    B.seed(5); perm = B.permutation(9)
    B.seed(5)
    got = np.concatenate([B.to_numpy(b[1]) for b in minibatches(x, y, 4, True)])
    assert np.array_equal(got, B.to_numpy(perm))


@pytest.mark.parametrize('bad', [0, -2, 1.5, '2', None, True])
def test_batch_size_must_be_a_positive_int(bad):
    with pytest.raises(ValueError):
        num_batches(5, bad)
    with pytest.raises(ValueError):
        next(minibatches(*data(5), bad, False))


def test_num_batches_values():
    assert [num_batches(n, 3) for n in (0, 1, 3, 4, 9, 10)] == [0, 1, 1, 2, 3, 4]


def compiled_model():
    model = Sequential(init_method = 'he_uniform')
    model.add(Dense(4, activation = 'relu', input_shape = (3,)))
    model.add(Dense(2, activation = 'softmax'))
    model.compile(loss = 'categorical_crossentropy', optimizer = 'adam')
    return model


def test_trainer_returns_python_floats_and_float32_outputs():
    B.set_floatx('float32')
    try:
        model = compiled_model()
        x     = np.random.RandomState(1).randn(6, 3)           # float64 caller data
        y     = np.eye(2)[[0, 1, 0, 1, 0, 1]]
        before = x.copy()
        loss, acc = model.train_on_batch(x, y)
        assert type(loss) is float and type(acc) is float
        loss, acc = model.test_on_batch(x, y)
        assert type(loss) is float and type(acc) is float
        assert B.dtype(model.predict(x)) == 'float32'
        assert np.array_equal(x, before) and x.dtype == np.float64
    finally:
        B.set_floatx('float64')


def test_evaluate_one_entry_per_batch_and_verbose_lines(capsys):
    model = compiled_model()
    x     = np.random.RandomState(2).randn(10, 3)
    y     = np.eye(2)[np.arange(10) % 2]
    stats = model.evaluate(x, y, batch_size = 4, shuffle_data = False, verbose = True)
    assert stats['valid_batches'] == 3 and len(stats['valid_loss']) == 3 and len(stats['valid_acc']) == 3
    lines = [l for l in capsys.readouterr().out.splitlines() if 'loss' in l]
    assert len(lines) == 3
    for line, l, a in zip(lines, stats['valid_loss'], stats['valid_acc']):
        assert '{:.4f}'.format(l) in line and '{:.4f}'.format(a) in line
