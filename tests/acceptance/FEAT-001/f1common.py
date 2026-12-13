# -*- coding: utf-8 -*-
"""Shared helpers of the FEAT-001 acceptance tests. Only the public interface of the library is used (numpy is used here to
build inputs and to compare, which is allowed in tests). torch is imported lazily, inside functions. The models M1 and M2 of
the specification (section 10) are built here; gen_recorded.py builds the flat models of AC-14 with its own functions."""

import os
import subprocess

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))

BACKENDS   = ['numpy', 'torch']
CONFIGS    = [('numpy', 'manual'), ('numpy', 'auto'), ('torch', 'manual'), ('torch', 'auto')]
CONFIG_IDS = ['-'.join(c) for c in CONFIGS]


def need(backend_name):
    """ skip the test when torch is wanted and not installed (allowed under tests/acceptance) """
    if backend_name == 'torch':
        pytest.importorskip('torch')


# ------------------------------------------------------------------ processes

def run(cmd, timeout = 3000, extra_env = None, drop_env = ('ZTLEARN_BACKEND', 'ZTLEARN_DIFF', 'PYTHONHASHSEED'), cwd = None):
    env = {k: v for k, v in os.environ.items() if k not in drop_env}
    env['PYTHONPATH'] = os.pathsep.join([ROOT, env.get('PYTHONPATH', '')])
    env['MPLBACKEND'] = 'Agg'
    env.update(extra_env or {})
    return subprocess.run(cmd, capture_output = True, text = True, env = env, cwd = cwd or ROOT, timeout = timeout)


# ------------------------------------------------------------------ conversion

def to_np(x):
    """ a numpy copy of a tensor, array, number or list, whatever the active backend """
    if hasattr(x, 'detach') and hasattr(x, 'cpu'):
        return np.array(x.detach().cpu().numpy(), copy = True)
    return np.array(x, copy = True)


def encode(a):
    a = np.asarray(a)
    return {'shape': list(a.shape), 'hex': [float(v).hex() for v in a.ravel()]}


def decode(d):
    return np.array([float.fromhex(h) for h in d['hex']], dtype = np.float64).reshape(d['shape'])


def assert_close(got, ref, rtol, atol, label = ''):
    got, ref = to_np(got), to_np(ref)
    assert got.shape == ref.shape, '{} shapes {} {}'.format(label, got.shape, ref.shape)
    assert np.allclose(got, ref, rtol = rtol, atol = atol, equal_nan = False), \
        '{} max abs diff {:.3g}'.format(label, float(np.max(np.abs(got - ref))) if got.size else 0.0)


def assert_equal(got, ref, label = ''):
    got, ref = to_np(got), to_np(ref)
    assert got.shape == ref.shape, '{} shapes {} {}'.format(label, got.shape, ref.shape)
    assert np.array_equal(got, ref), '{} not bit-for-bit equal, max abs diff {:.3g}'.format(
        label, float(np.max(np.abs(got - ref))) if got.size else 0.0)


# ------------------------------------------------------------------ configuration

def setup(backend_name = 'numpy', mode = 'manual', floatx = 'float64', seed = 11):
    """ select the backend, the mode and the float type, and seed the backend generator. the conftest restores them """
    from ztlearn import backend as B
    B.set_backend(backend_name)
    B.set_floatx(floatx)
    B.set_differentiation(mode)
    B.seed(seed)
    return B


def as_input(a):
    from ztlearn import backend as B
    return B.asarray(a, dtype = B.floatx())


def set_params(params, arrays):
    from ztlearn import backend as B
    assert len(params) == len(arrays)
    for p, a in zip(params, arrays):
        p.value[...] = B.asarray(a, dtype = B.dtype(p.value))


def seeded_weights(params, seed, scale = 0.4):
    rng = np.random.RandomState(seed)
    return [scale * rng.uniform(-1., 1., tuple(p.value.shape)) for p in params]


def seed_params(params, seed, scale = 0.4):
    """ overwrite every parameter with values of a seeded numpy generator (the same on every backend) """
    set_params(params, seeded_weights(params, seed, scale))


def optimizer(lr = 0.01):
    from ztlearn.optimizers import register_opt
    return register_opt(optimizer_name = 'adam', lr = lr)


# ------------------------------------------------------------------ models M1 and M2 (specification, section 10)

def m1_layers():
    from ztlearn.dl.layers import Dense, Dropout, Residual, Stack
    return [Dense(8, input_shape = (6,)),
            Residual(Dense(8, activation = 'relu'), Dense(8)),
            Residual(Stack(Dense(8, activation = 'tanh')), Dropout(0.0)),
            Dense(3, activation = 'softmax')]


def m2_layers():
    from ztlearn.dl.layers import Conv2D, Residual, BatchNormalization, Activation, Flatten, Dense
    return [Conv2D(2, kernel_size = (3, 3), input_shape = (2, 6, 6), padding = 'same'),
            Residual(Conv2D(2, kernel_size = (3, 3), padding = 'same'), BatchNormalization(), Activation('relu')),
            Flatten(),
            Dense(3, activation = 'softmax')]


LAYERS = {'m1': m1_layers, 'm2': m2_layers}


def build_model(kind, init_method = 'he_normal', weight_seed = 700, compile_model = True):
    """ M1 or M2 on the active backend. every parameter gets seeded values (weight_seed), the same on every backend """
    from ztlearn.dl.models import Sequential
    model = Sequential(init_method = init_method)
    for layer in LAYERS[kind]():
        model.add(layer)
    if compile_model:
        model.compile(loss = 'categorical_crossentropy', optimizer = optimizer())
    if weight_seed is not None:
        seed_params(model.parameters(), weight_seed)
    return model


def model_data(kind, n = 6, seed = 800):
    """ numpy inputs and one-hot labels (3 classes) for M1 (n, 6) or M2 (n, 2, 6, 6) """
    rng   = np.random.RandomState(seed)
    shape = (n, 6) if kind == 'm1' else (n, 2, 6, 6)
    return 0.8 * rng.randn(*shape), np.eye(3)[rng.randint(0, 3, n)]


def train_steps(model, x, y, count = 3, first_epoch = 1):
    out = []
    for i in range(count):
        out.append(model.train_on_batch(x, y, epoch_num = first_epoch + i, batch_num = i, batch_size = len(x)))
    return out


def engine_grads(model, x, y):
    """ the gradients of the engine of the active mode on one batch, by parameter name """
    from ztlearn import backend as B
    from ztlearn.differentiation import get_engine
    engine = get_engine()
    xb, yb = B.asarray(x, dtype = B.floatx()), B.asarray(y, dtype = B.floatx())
    loss, _ = engine.gradients(model, model.objective, xb, yb)
    grads = {p.name: to_np(p.grad) for p in model.parameters() if p.trainable}
    engine.release(model)
    return loss, grads


def param_values(model):
    return {p.name: to_np(p.value) for p in model.parameters()}


def forbid_manual_backward(monkeypatch, model):
    """ the backward of every layer class of the model (containers included, nested layers included), of every activation
    and of every objective is replaced by a function that raises """
    from ztlearn.activations import ActivationFunction
    from ztlearn.objectives import ObjectiveFunction

    def raiser(*args, **kwargs):
        raise AssertionError('a hand-written backward pass was called in auto mode')

    for cls in {type(layer) for layer in model.all_layers()}:
        monkeypatch.setattr(cls, 'backward', raiser)
    monkeypatch.setattr(ActivationFunction, 'backward', raiser)
    for cls in ActivationFunction._functions.values():
        for attr in ('derivative', 'backward', 'derivative_from_output'):
            if attr in cls.__dict__:
                monkeypatch.setattr(cls, attr, raiser)
    monkeypatch.setattr(ObjectiveFunction, 'backward', raiser)
    for cls in ObjectiveFunction._functions.values():
        for attr in ('derivative', 'backward'):
            if attr in cls.__dict__:
                monkeypatch.setattr(cls, attr, raiser)


# ------------------------------------------------------------------ names (specification 4.2, models M1 and M2)

M1_ALL = [('dense_1', 'Dense'),
          ('residual_1', 'Residual'),
          ('residual_1/dense_1', 'Dense'),
          ('residual_1/activation_1', 'Activation'),
          ('residual_1/dense_2', 'Dense'),
          ('residual_2', 'Residual'),
          ('residual_2/stack_1', 'Stack'),
          ('residual_2/stack_1/dense_1', 'Dense'),
          ('residual_2/stack_1/activation_1', 'Activation'),
          ('residual_2/dropout_1', 'Dropout'),
          ('dense_2', 'Dense'),
          ('activation_1', 'Activation')]

M1_PARAMS = ['dense_1/weights', 'dense_1/bias',
             'residual_1/dense_1/weights', 'residual_1/dense_1/bias',
             'residual_1/dense_2/weights', 'residual_1/dense_2/bias',
             'residual_2/stack_1/dense_1/weights', 'residual_2/stack_1/dense_1/bias',
             'dense_2/weights', 'dense_2/bias']

M2_ALL = [('conv2d_1', 'Conv2D'),
          ('residual_1', 'Residual'),
          ('residual_1/conv2d_1', 'Conv2D'),
          ('residual_1/batchnormalization_1', 'BatchNormalization'),
          ('residual_1/activation_1', 'Activation'),
          ('flatten_1', 'Flatten'),
          ('dense_1', 'Dense'),
          ('activation_1', 'Activation')]

M2_PARAMS = ['conv2d_1/weights', 'conv2d_1/bias',
             'residual_1/conv2d_1/weights', 'residual_1/conv2d_1/bias',
             'residual_1/batchnormalization_1/gamma', 'residual_1/batchnormalization_1/beta',
             'dense_1/weights', 'dense_1/bias']

BN_KEYS = ['residual_1/batchnormalization_1/' + n for n in ('gamma', 'beta', 'running_mean', 'running_var')]


def find(model, name):
    for layer in model.all_layers():
        if layer.name == name:
            return layer
    raise AssertionError('no layer named {} in {}'.format(name, [l.name for l in model.all_layers()]))


# ------------------------------------------------------------------ attribute scan (AC-10)

def deep_values(value, depth = 0):
    """ value and everything inside it, through lists, tuples and dicts """
    yield value
    if depth < 6:
        if isinstance(value, (list, tuple)):
            for v in value:
                for u in deep_values(v, depth + 1):
                    yield u
        elif isinstance(value, dict):
            for v in value.values():
                for u in deep_values(v, depth + 1):
                    yield u


def leftovers(layers, backend_name):
    """ (layer name, attribute, kind) for every Variable (numpy) or graph-holding tensor (torch) a layer still keeps """
    found = []
    if backend_name == 'numpy':
        from ztlearn.autodiff.variable import Variable
        bad = lambda v: isinstance(v, Variable)
    else:
        import torch
        bad = lambda v: isinstance(v, torch.Tensor) and (v.requires_grad or v.grad_fn is not None)
    for layer in layers:
        for attr, value in vars(layer).items():
            for inner in deep_values(value):
                if bad(inner):
                    found.append((layer.name, attr, type(inner).__name__))
    return found


# ------------------------------------------------------------------ finite differences (AC-03, AC-12)

def central_difference(func, array, eps = 1e-6):
    """ numerical gradient of func() with respect to the numpy array (perturbed in place and restored) """
    grad = np.zeros(array.shape)
    flat, gflat = array.reshape(-1), grad.reshape(-1)
    for i in range(flat.size):
        keep    = flat[i]
        flat[i] = keep + eps
        up      = func()
        flat[i] = keep - eps
        down    = func()
        flat[i] = keep
        gflat[i] = (up - down) / (2. * eps)
    return grad
