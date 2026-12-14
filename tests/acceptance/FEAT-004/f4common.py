# -*- coding: utf-8 -*-
"""Shared helpers of the FEAT-004 acceptance tests. Only the public interface of the library is used. numpy is used here to build
inputs, to compare and for finite differences (allowed in tests); the EXPECTED values come from Python's `math` module and plain
Python loops over lists (max-shifted log-sum-exp, math.fsum), never from a numpy or torch function. torch is imported lazily."""

import math
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))

BACKENDS   = ['numpy', 'torch']
CONFIGS    = [('numpy', 'manual'), ('numpy', 'auto'), ('torch', 'manual'), ('torch', 'auto')]
CONFIG_IDS = ['-'.join(c) for c in CONFIGS]
DTYPES     = ['float32', 'float64']

NEW_NAMES = ['sparse_categorical_crossentropy', 'scce']

OLD_OBJECTIVES = {'svm': 'HingeLoss', 'hinge': 'HingeLoss', 'hinge_loss': 'HingeLoss',
                  'huber': 'HuberLoss', 'huber_loss': 'HuberLoss',
                  'kld': 'KLDivergence', 'kullback_leibler_divergence': 'KLDivergence',
                  'mse': 'MeanSquaredError', 'mean_squared_error': 'MeanSquaredError',
                  'hld': 'HellingerDistance', 'hellinger_distance': 'HellingerDistance',
                  'bce': 'BinaryCrossEntropy', 'binary_crossentropy': 'BinaryCrossEntropy',
                  'cce': 'CategoricalCrossEntropy', 'categorical_crossentropy': 'CategoricalCrossEntropy'}
OLD_3D = [n for n in OLD_OBJECTIVES if n not in ('svm', 'hinge', 'hinge_loss')]   # hinge loss is 2-D only


def need(backend_name):
    if backend_name == 'torch':
        pytest.importorskip('torch')


def run(cmd, timeout = 6000, extra_env = None, drop_env = ('ZTLEARN_BACKEND', 'ZTLEARN_DIFF', 'PYTHONHASHSEED'), cwd = None):
    env = {k: v for k, v in os.environ.items() if k not in drop_env}
    env['PYTHONPATH'] = os.pathsep.join([ROOT, env.get('PYTHONPATH', '')])
    env['MPLBACKEND'] = 'Agg'
    env.update(extra_env or {})
    return subprocess.run(cmd, capture_output = True, text = True, env = env, cwd = cwd or ROOT, timeout = timeout)


def pytest_cmd(targets, extra = ()):
    return [sys.executable, '-m', 'pytest'] + list(targets) + ['-q', '-p', 'no:cacheprovider'] + list(extra)


# ------------------------------------------------------------------ configuration and conversion

def setup(backend_name = 'numpy', mode = 'manual', floatx = 'float64', seed = 11):
    from ztlearn import backend as B
    need(backend_name)
    B.set_backend(backend_name)
    B.set_floatx(floatx)
    B.set_differentiation(mode)
    B.seed(seed)
    return B


def to_np(x):
    if hasattr(x, 'detach') and hasattr(x, 'cpu'):
        return np.array(x.detach().cpu().numpy(), copy = True)
    return np.array(x, copy = True)


def dtype_name(x):
    return to_np(x).dtype.name


def given(a):
    """ the array in the active backend's native form (a tensor on torch, an array on numpy), with its own dtype """
    from ztlearn import backend as B
    a = np.asarray(a)
    return B.asarray(np.array(a, copy = True), dtype = str(a.dtype))


def logits_in(z, dtype):
    from ztlearn import backend as B
    return B.asarray(np.array(z, dtype = dtype, copy = True), dtype = dtype)


def objective(name = 'scce'):
    from ztlearn.objectives import ObjectiveFunction
    return ObjectiveFunction(name)


def assert_close(got, ref, atol, label = '', rtol = 0.0):
    g, r = to_np(got), np.asarray(ref)
    assert g.shape == r.shape, '{} shape {} != {}'.format(label, g.shape, r.shape)
    assert np.all(np.isfinite(g)), '{} has non-finite values'.format(label)
    assert np.allclose(g.astype(np.float64), r.astype(np.float64), rtol = rtol, atol = atol), \
        '{} max abs diff {:.3g}'.format(label, float(np.max(np.abs(g.astype(np.float64) - r.astype(np.float64)))) if g.size else 0.0)


def scalar(x):
    """ a 0-d result (python number, numpy scalar or 0-d tensor) as a python float """
    a = to_np(x)
    assert a.shape == (), 'expected a scalar, got shape {}'.format(a.shape)
    return float(a)


# ------------------------------------------------------------------ references (section 4): math module and Python loops only

def _rows(z):
    z = np.asarray(z, dtype = np.float64)
    return z.reshape(-1, z.shape[-1]).tolist()


def ref_lse(row):
    """ log(sum(exp(row))) with the row maximum taken out, summed exactly """
    m = max(row)
    return m + math.log(math.fsum(math.exp(v - m) for v in row))


def ref_loss(z, y):
    """ mean over the batch axis of the sum over the other axes of -log p[..., y] """
    z      = np.asarray(z, dtype = np.float64)
    labels = np.asarray(y).astype(np.int64).reshape(-1).tolist()
    return math.fsum(ref_lse(r) - r[k] for r, k in zip(_rows(z), labels)) / z.shape[0]


def ref_grad(z, y):
    """ (softmax(z) - onehot(y)) / N, the shape of z """
    z      = np.asarray(z, dtype = np.float64)
    labels = np.asarray(y).astype(np.int64).reshape(-1).tolist()
    n      = z.shape[0]
    out    = []
    for r, k in zip(_rows(z), labels):
        l = ref_lse(r)
        out.append([(math.exp(v - l) - (1.0 if j == k else 0.0)) / n for j, v in enumerate(r)])
    return np.array(out, dtype = np.float64).reshape(z.shape)


def ref_accuracy(z, y):
    """ the fraction of positions whose first largest logit is at the label """
    labels = np.asarray(y).astype(np.int64).reshape(-1).tolist()
    hits   = 0
    for r, k in zip(_rows(z), labels):
        best = max(range(len(r)), key = lambda j: r[j])      # the first maximum
        hits += 1 if best == k else 0
    return hits / len(labels)


def fd_grad(scalar_fn, x, h = 1e-6):
    x    = np.array(x, dtype = np.float64, copy = True)
    grad = np.zeros_like(x)
    flat = x.reshape(-1)
    g    = grad.reshape(-1)
    for i in range(flat.size):
        old     = flat[i]
        flat[i] = old + h
        up      = scalar_fn(x.copy())
        flat[i] = old - h
        down    = scalar_fn(x.copy())
        flat[i] = old
        g[i]    = (up - down) / (2 * h)
    return grad


# ------------------------------------------------------------------ cases

def _case(shape, seed, scale = 1.0, labels = None):
    rng = np.random.RandomState(seed)
    z   = scale * rng.randn(*shape)
    c   = shape[-1]
    y   = rng.randint(0, c, shape[:-1]) if labels is None else np.array(labels, dtype = np.int64).reshape(shape[:-1])
    return z, y.astype(np.int64)


def _smallest(z):
    return np.argmin(z, axis = -1).astype(np.int64)


def loss_cases():
    """ (id, logits float64, labels int64): the cases of section 8 whose values stay small enough for float32 (the +-1000 cases are
    AC-03). """
    cases = []
    z, y = _case((5, 4), 101, 2.0);                  cases.append(('random-2d', z, y))
    cases.append(('equal-2d', np.full((3, 5), 3.0), np.array([0, 2, 4], dtype = np.int64)))
    z, y = _case((4, 5), 102, 1.0);  z[1, 2] = 40.0; y[1] = 0;  cases.append(('one-large-label-elsewhere', z, y))
    z, y = _case((4, 5), 103, 1.0);  z[2, 3] = -40.0; y[2] = 3; cases.append(('one-very-negative-at-label', z, y))
    z, _ = _case((6, 5), 104, 2.0);                  cases.append(('label-at-smallest', z, _smallest(z)))
    z, y = _case((4, 1), 105, 1.0, labels = [0, 0, 0, 0]);  cases.append(('c1', z, y))
    z, y = _case((4, 2), 106, 1.5);                  cases.append(('c2', z, y))
    z, y = _case((3, 1000), 107, 1.0);               cases.append(('c1000', z, y))
    z, y = _case((1, 5), 108, 1.0);                  cases.append(('batch1', z, y))
    z, y = _case((4, 5), 109, 1.0, labels = [2, 2, 2, 2]);  cases.append(('same-class', z, y))
    z, y = _case((6, 6), 110, 1.0, labels = [0, 1, 2, 3, 4, 5]);  cases.append(('every-class', z, y))
    z, y = _case((2, 3, 4), 111, 1.5);               cases.append(('random-3d', z, y))
    z, y = _case((3, 1, 5), 112, 1.0);               cases.append(('t1-3d', z, y))
    cases.append(('equal-3d', np.zeros((1, 2, 2)), np.array([[0, 1]], dtype = np.int64)))
    z, y = _case((2, 3, 1), 113, 1.0, labels = [0] * 6); cases.append(('c1-3d', z, y))
    z, y = _case((2, 2, 1000), 114, 1.0);            cases.append(('c1000-3d', z, y))
    z, _ = _case((2, 3, 5), 115, 2.0);               cases.append(('label-at-smallest-3d', z, _smallest(z)))
    z, y = _case((1, 4, 3), 116, 1.0);               cases.append(('batch1-3d', z, y))
    return cases


LOSS_CASES    = loss_cases()
LOSS_CASE_IDS = [c[0] for c in LOSS_CASES]

LABEL_FORMS = ['int32', 'int64', 'uint8', 'float32', 'float64', 'list']


def label_variants(y):
    """ {form: labels in that form} for every label form of section 8 that can hold y (uint8 needs labels below 256) """
    y   = np.asarray(y)
    out = {}
    for form in LABEL_FORMS:
        if form == 'list':
            out[form] = y.tolist()
        elif form == 'uint8' and y.size and y.max() > 255:
            continue
        else:
            out[form] = y.astype(form)
    return out


def native_labels(labels):
    """ labels in the active backend's native form: arrays become tensors on torch; lists stay lists """
    if isinstance(labels, list):
        return labels
    return given(labels)


def big_cases():
    """ (id, logits float64, labels int64): +-1000, label at the smallest logit, C = 1, 3-D """
    out = []
    base = np.zeros((4, 5))
    z = base.copy(); z[0, 2] = 1000.0; z[1, 2] = 1000.0; z[2, 4] = -1000.0; z[3, 1] = -1000.0
    out.append(('one-big-per-row', z, np.array([2, 0, 4, 1])))      # rows 0: label at +1000, 1: label elsewhere, 2: label at -1000, 3: at -1000
    out.append(('all-plus', np.full((3, 4), 1000.0), np.array([0, 1, 3])))
    out.append(('all-minus', np.full((3, 4), -1000.0), np.array([2, 2, 0])))
    out.append(('mixed-signs', np.array([[1000., -1000., 1000.], [-1000., 1000., -1000.]]), np.array([1, 2])))
    rng = np.random.RandomState(301)
    z = rng.uniform(-1000., 1000., (6, 7))
    out.append(('random-1000-smallest', z, np.argmin(z, axis = 1)))
    z = rng.uniform(-1000., 1000., (6, 7))
    out.append(('random-1000-largest', z, np.argmax(z, axis = 1)))
    z = rng.uniform(-1000., 1000., (2, 3, 6))
    out.append(('random-1000-smallest-3d', z, np.argmin(z, axis = -1)))
    z = np.zeros((2, 2, 4)); z[0, 0, 1] = -1000.0; z[1, 1, 3] = 1000.0
    out.append(('mixed-3d', z, np.array([[1, 0], [0, 3]])))
    return [(i, z, y.astype(np.int64)) for i, z, y in out]



# ------------------------------------------------------------------ engines and models

def seeded_weights(params, seed, scale = 0.4):
    rng = np.random.RandomState(seed)
    return [scale * rng.uniform(-1., 1., tuple(p.value.shape)) for p in params]


def seed_params(params, seed, scale = 0.4):
    from ztlearn import backend as B
    for p, a in zip(params, seeded_weights(params, seed, scale)):
        p.value[...] = B.asarray(a, dtype = B.dtype(p.value))


def param_values(model):
    return {p.name: to_np(p.value) for p in model.parameters()}


def optimizer(lr = 0.01, name = 'adam'):
    from ztlearn.optimizers import register_opt
    return register_opt(optimizer_name = name, lr = lr)


def engine_grads(model, x, y, label_dtype = None):
    """ (loss, accuracy, {parameter name: gradient as numpy}) of the engine of the active mode for one batch of the model's own
    objective. The label batch is given in label_dtype (the floatx when None), as the Trainer does. """
    from ztlearn import backend as B
    from ztlearn.differentiation import get_engine
    engine = get_engine()
    data   = B.asarray(np.array(x), dtype = B.floatx())
    label  = B.asarray(np.array(y), dtype = label_dtype or B.floatx())
    loss, acc = engine.gradients(model, model.objective, data, label)
    grads = {p.name: to_np(p.grad) for p in model.parameters() if p.trainable and p.grad is not None}
    for p in model.parameters():
        p.grad = None
    engine.release(model)
    return loss, acc, grads


def forbid_manual_backward(monkeypatch):
    """ the derivative and backward of every objective, of the activation dispatcher and of every layer class raise """
    from ztlearn.activations import ActivationFunction
    from ztlearn.objectives import ObjectiveFunction

    def raiser(*args, **kwargs):
        raise AssertionError('a hand-written backward pass was called in auto mode')

    monkeypatch.setattr(ObjectiveFunction, 'backward', raiser)
    for cls in set(ObjectiveFunction._functions.values()):
        for attr in ('derivative', 'backward'):
            if attr in cls.__dict__:
                monkeypatch.setattr(cls, attr, raiser)
    monkeypatch.setattr(ActivationFunction, 'backward', raiser)


def dense_model(classes = 3, features = 4, loss = 'scce', last_activation = None, hidden = 8, lr = 0.02, opt = 'adam'):
    from ztlearn.dl.layers import Dense
    from ztlearn.dl.models import Sequential
    model = Sequential(init_method = 'he_uniform')
    model.add(Dense(hidden, activation = 'tanh', input_shape = (features,)))
    if last_activation:
        model.add(Dense(classes, activation = last_activation))
    else:
        model.add(Dense(classes))
    model.compile(loss = loss, optimizer = optimizer(lr, opt))
    return model


def sequence_model(vocab = 5, length = 4, loss = 'scce', last_activation = None, lr = 0.1):
    """ model B of the specification: Embedding(V, C) then LayerNormalization, (N, T, C) logits (and a softmax layer when asked) """
    from ztlearn.dl.layers import Embedding, LayerNormalization, Activation
    from ztlearn.dl.models import Sequential
    model = Sequential(init_method = 'he_uniform')
    model.add(Embedding(vocab, vocab, input_length = length))
    model.add(LayerNormalization())
    if last_activation:
        model.add(Activation(last_activation))
    model.compile(loss = loss, optimizer = optimizer(lr))
    return model


class Recorder:
    """ what the engine and the objective received """

    def __init__(self):
        self.engine_calls    = []     # (data dtype name, label dtype name, label values, data values)
        self.objective_calls = []     # (method, predictions dtype name, label dtype name, label values)


def record_calls(monkeypatch):
    """ wrap, for the engine class of the active mode, gradients, and for ObjectiveFunction, forward and accuracy: each call is
    recorded and then passed on to the real method. Returns the Recorder. """
    from ztlearn.differentiation import get_engine
    from ztlearn.objectives import ObjectiveFunction
    rec = Recorder()
    cls = type(get_engine())
    original_gradients = cls.gradients

    def gradients(self, model, objective, batch_data, batch_label):
        rec.engine_calls.append((dtype_name(batch_data), dtype_name(batch_label), to_np(batch_label), to_np(batch_data)))
        return original_gradients(self, model, objective, batch_data, batch_label)

    monkeypatch.setattr(cls, 'gradients', gradients)

    for method in ('forward', 'accuracy'):
        def wrap(original, method = method):
            def wrapper(self, predictions, targets, *args, **kwargs):
                rec.objective_calls.append((method, dtype_name(predictions), dtype_name(targets), to_np(targets)))
                return original(self, predictions, targets, *args, **kwargs)
            return wrapper
        monkeypatch.setattr(ObjectiveFunction, method, wrap(getattr(ObjectiveFunction, method)))
    return rec


# ------------------------------------------------------------------ stored records of the 15 earlier objectives (AC-15), also used by gen_stored.py

def encode(a):
    a = np.asarray(a)
    return {'dtype': a.dtype.name, 'shape': list(a.shape), 'hex': [float(v).hex() for v in a.astype(np.float64).ravel().tolist()]}


def decode(d):
    return np.array([float.fromhex(h) for h in d['hex']], dtype = d['dtype']).reshape(d['shape'])


def _distribution(rng, shape):
    p = rng.uniform(0.1, 1.0, shape)
    return p / p.sum(axis = -1, keepdims = True)


def old_inputs(class_name, shape, seed):
    """ (predictions, targets) of float64 for the earlier objective class, of shape (N, C) or (N, T, C), seeded numpy only """
    rng = np.random.RandomState(seed)
    c   = shape[-1]
    onehot = np.eye(c)[rng.randint(0, c, shape[:-1])]
    if class_name == 'CategoricalCrossEntropy':
        return _distribution(rng, shape), onehot
    if class_name in ('KLDivergence', 'HellingerDistance'):
        return _distribution(rng, shape), _distribution(rng, shape)
    if class_name == 'BinaryCrossEntropy':
        return rng.uniform(0.1, 0.9, shape), rng.randint(0, 2, shape).astype(np.float64)
    if class_name == 'HingeLoss':
        return rng.uniform(-2, 2, shape), onehot
    return rng.uniform(-2, 2, shape), rng.uniform(-2, 2, shape)


def _outcome(fn):
    try:
        r = fn()
    except Exception as exc:           # recorded as it is: the same error must come back afterwards
        return {'error': type(exc).__name__}
    a = np.asarray(to_np(r))
    out = encode(a)
    out['type'] = type(r).__name__
    return out


OLD_SHAPES = [('2d', (4, 3)), ('3d', (2, 3, 4))]


def old_objective_records():
    """ forward, backward and accuracy of each earlier registry name on seeded inputs, numpy backend, manual mode, float32 and
    float64. Only the public interface is used. """
    from ztlearn import backend as B
    from ztlearn.objectives import ObjectiveFunction
    B.set_backend('numpy')
    B.set_differentiation('manual')
    out = {}
    for name, class_name in sorted(OLD_OBJECTIVES.items()):
        for tag, shape in OLD_SHAPES:
            if tag == '3d' and name not in OLD_3D:
                continue
            for dtype in DTYPES:
                B.set_floatx(dtype)
                p, t = old_inputs(class_name, shape, 700 + len(name) * 7 + shape[-1])
                p, t = p.astype(dtype), t.astype(dtype)
                obj  = ObjectiveFunction(name)
                out['{}/{}/{}'.format(name, tag, dtype)] = {
                    'forward'  : _outcome(lambda: obj.forward(p.copy(), t.copy())),
                    'backward' : _outcome(lambda: obj.backward(p.copy(), t.copy())),
                    'accuracy' : _outcome(lambda: obj.accuracy(p.copy(), t.copy()))}
    B.set_floatx('float32')
    return out
