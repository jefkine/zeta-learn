# -*- coding: utf-8 -*-
"""Shared helpers of the REFAC-010 acceptance tests. Only the public interface of the library is used (numpy is used here
to build inputs and to compare, which is allowed in tests). torch is imported lazily, inside functions. The configurations
and the seeded weights are also used by gen_recorded.py, which records the numbers of commit e2a2e47."""

import contextlib
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))

# shape key -> batch, steps, inputs (per-step input size), units (hidden size)
SHAPES = {
    'std'   : dict(batch = 3, steps = 8, inputs = 5, units = 7),
    'tiny'  : dict(batch = 1, steps = 1, inputs = 4, units = 6),
    'train' : dict(batch = 4, steps = 5, inputs = 4, units = 5),
}

# (kind, bptt_truncate): configurations C of the spec, section 10
KINDS = [('rnn', 1), ('rnn', 5), ('rnn', 8), ('rnn', 20), ('gru', None), ('lstm', None)]

SEED_BASE = {'rnn': 100, 'gru': 200, 'lstm': 300}
SEED_SHAPE = {'std': 0, 'tiny': 50, 'train': 70}


def config_id(kind, trunc, shape_key):
    return '{}{}-{}'.format(kind, '' if trunc is None else '-t{}'.format(trunc), shape_key)


def all_configs():
    return [(k, t, s) for s in ('std', 'tiny') for k, t in KINDS]


CONFIG_IDS = [config_id(*c) for c in all_configs()]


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


def set_mode(mode):
    from ztlearn import backend as B
    B.set_differentiation(mode)


@contextlib.contextmanager
def using(name, floatx = None):
    from ztlearn import backend as B
    previous = B.get_backend()
    B.set_backend(name)
    old = B.floatx()
    try:
        if floatx is not None:
            B.set_floatx(floatx)
        yield B
    finally:
        B.set_floatx(old)
        B.set_backend(previous)


def assert_close(got, ref, rtol, atol, label = ''):
    got, ref = to_np(got), np.asarray(ref)
    assert got.shape == ref.shape, '{} shapes {} {}'.format(label, got.shape, ref.shape)
    assert np.allclose(got, ref, rtol = rtol, atol = atol, equal_nan = False), \
        '{} max abs diff {:.3g}'.format(label, float(np.max(np.abs(got - ref))) if got.size else 0.0)


# ------------------------------------------------------------------ layers

def make_layer(kind, units, trunc = None):
    from ztlearn.dl import layers
    if kind == 'rnn':
        return layers.RNN(units, bptt_truncate = trunc)
    return {'gru': layers.GRU, 'lstm': layers.LSTM}[kind](units)


def build_layer(kind, trunc, shape_key, arrays = None):
    """ the layer of the configuration, built on the active backend; parameters overwritten in place with `arrays`
    (numpy, parameter order) when given. returns (layer, numpy data dict) where data has x, g and w (the weights) """
    shape = SHAPES[shape_key]
    layer = make_layer(kind, shape['units'], trunc)
    layer.weight_initializer = 'he_uniform'
    layer.build((shape['steps'], shape['inputs']))
    data = layer_data(kind, shape_key, [tuple(p.value.shape) for p in layer.parameters()])
    set_params(layer.parameters(), data['w'] if arrays is None else arrays)
    return layer, data


def layer_data(kind, shape_key, shapes):
    """ seeded numpy x (batch, steps, inputs), upstream gradient g (same shape) and weights w (one array per shape) """
    s   = SHAPES[shape_key]
    rng = np.random.RandomState(SEED_BASE[kind] + SEED_SHAPE[shape_key])
    x   = 0.8 * rng.randn(s['batch'], s['steps'], s['inputs'])
    g   = rng.randn(s['batch'], s['steps'], s['inputs'])
    w   = [rng.uniform(-0.5, 0.5, sh) for sh in shapes]
    return {'x': x, 'g': g, 'w': w}


def set_params(params, arrays):
    from ztlearn import backend as B
    assert len(params) == len(arrays)
    for p, a in zip(params, arrays):
        p.value[...] = B.asarray(a, dtype = B.dtype(p.value))


def as_input(a):
    from ztlearn import backend as B
    return B.asarray(a, dtype = B.floatx())


def run_layer(layer, x, g):
    """ forward(x, True) then backward(g): returns numpy out, dx and the list of parameter grads (None when unset) """
    out = layer.forward(as_input(x), True)
    dx  = layer.backward(as_input(g))
    return to_np(out), to_np(dx), [None if p.grad is None else to_np(p.grad) for p in layer.parameters()]


def param_info(layer):
    return [[p.name, list(p.value.shape), to_np(p.value).dtype.name] for p in layer.parameters()]


# ------------------------------------------------------------------ stacks (AC-06)

STACKS = [(('rnn', 5), ('gru', None)), (('gru', None), ('lstm', None)), (('lstm', None), ('rnn', 5))]


def stack_id(stack):
    return '+'.join(config_id(k, t, 'std') for k, t in stack)


def build_stack(stack):
    """ two recurrent layers of shape 'std' (same weights on every backend) and the data x, g """
    layers, arrays = [], []
    for i, (kind, trunc) in enumerate(stack):
        shape = SHAPES['std']
        layer = make_layer(kind, shape['units'], trunc)
        layer.weight_initializer = 'he_uniform'
        layer.build((shape['steps'], shape['inputs']))
        rng = np.random.RandomState(400 + 10 * STACKS.index(stack) + i)
        w   = [rng.uniform(-0.5, 0.5, tuple(p.value.shape)) for p in layer.parameters()]
        set_params(layer.parameters(), w)
        layers.append(layer)
    rng = np.random.RandomState(499)
    s   = SHAPES['std']
    x   = 0.8 * rng.randn(s['batch'], s['steps'], s['inputs'])
    g   = rng.randn(s['batch'], s['steps'], s['inputs'])
    return layers, x, g


def run_stack(layers, x, g, freeze_first = False):
    if freeze_first:
        layers[0].trainable = False
    h = as_input(x)
    for layer in layers:
        h = layer.forward(h, True)
    out = to_np(h)
    d = as_input(g)
    for layer in reversed(layers):
        d = layer.backward(d)
    return out, to_np(d), [[None if p.grad is None else to_np(p.grad) for p in layer.parameters()] for layer in layers]


# ------------------------------------------------------------------ models (AC-07, AC-08, AC-09)

def build_model(kind, trunc, shape_key, backend_name = None, mode = None, floatx = None, weights = True, scale = 0.3):
    """ layer -> Flatten -> Dense(3, softmax), categorical_crossentropy, adam (lr 0.01). When given, the backend, the mode and
    the floatx are set first. With weights = True every parameter is overwritten with seeded values (same on every backend). """
    from ztlearn import backend as B
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Flatten, Dense
    from ztlearn.optimizers import register_opt
    if backend_name is not None:
        B.set_backend(backend_name)
    if floatx is not None:
        B.set_floatx(floatx)
    if mode is not None:
        set_mode(mode)
    shape = SHAPES[shape_key]
    B.seed(3)
    model = Sequential(init_method = 'he_uniform')
    layer = make_layer(kind, shape['units'], trunc)
    layer.input_shape = (shape['steps'], shape['inputs'])
    model.add(layer)
    model.add(Flatten())
    model.add(Dense(3, activation = 'softmax'))
    model.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
    if weights:
        rng = np.random.RandomState(900 + SEED_BASE[kind] + SEED_SHAPE[shape_key])
        set_params(model.parameters(), [scale * rng.uniform(-1., 1., tuple(p.value.shape)) for p in model.parameters()])
    return model


def model_data(kind, shape_key, n_batches = 3):
    """ numpy data (n_batches * batch, steps, inputs) and one-hot labels (3 classes) """
    s   = SHAPES[shape_key]
    rng = np.random.RandomState(950 + SEED_BASE[kind] + SEED_SHAPE[shape_key])
    n   = n_batches * s['batch']
    return 0.7 * rng.randn(n, s['steps'], s['inputs']), np.eye(3)[rng.randint(0, 3, n)]


def train_steps(model, kind, shape_key, count = 5):
    """ count train_on_batch calls on the batches of model_data (cycling). returns the list of (loss, acc) """
    s    = SHAPES[shape_key]
    x, y = model_data(kind, shape_key)
    out  = []
    for i in range(count):
        j  = i % 3
        sl = slice(j * s['batch'], (j + 1) * s['batch'])
        out.append(model.train_on_batch(x[sl], y[sl], epoch_num = i + 1, batch_num = i, batch_size = s['batch']))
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


def forbid_manual_backward(monkeypatch, model):
    """ every layer backward of the model and every activation / objective backward and derivative is replaced by a
    function that raises (as REFAC-008 does) """
    from ztlearn.activations import ActivationFunction
    from ztlearn.objectives import ObjectiveFunction

    def raiser(*args, **kwargs):
        raise AssertionError('a hand-written backward pass was called in auto mode')

    for cls in {type(layer) for layer in model.layers}:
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
