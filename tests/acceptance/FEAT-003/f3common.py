# -*- coding: utf-8 -*-
"""Shared helpers of the FEAT-003 acceptance tests. Only the public interface of the library is used. numpy is used here to build
inputs and to compare, which is allowed in tests; the EXPECTED values come from Python's `math` module and plain Python loops over
lists (never from a numpy or torch function of the same name as the function under test). torch is imported lazily."""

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

NEW_ACTS = ['gelu', 'silu', 'swish']
OLD_ACTS = {'elu': 'ELU', 'selu': 'SELU', 'relu': 'ReLU', 'tanh': 'TanH', 'linear': 'Linear', 'identity': 'Linear', 'sigmoid': 'Sigmoid',
            'softmax': 'Softmax', 'softplus': 'SoftPlus', 'leaky_relu': 'LeakyReLU', 'elliot_sigmoid': 'ElliotSigmoid'}

KINDS       = ['ln', 'rms']
CLASS_NAME  = {'ln': 'LayerNormalization', 'rms': 'RMSNorm'}
DEFAULT_EPS = {'ln': 1e-5, 'rms': 1e-6}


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


def is_tensor(x):
    import torch
    return isinstance(x, torch.Tensor)


def given(a):
    """ the array in the active backend's native form (a tensor on torch, an array on numpy) """
    from ztlearn import backend as B
    return B.asarray(np.array(a, copy = True), dtype = str(np.asarray(a).dtype))


def as_input(a):
    from ztlearn import backend as B
    return B.asarray(np.array(a, copy = True), dtype = B.floatx())


def assert_close(got, ref, atol, label = '', rtol = 0.0):
    g, r = to_np(got), np.asarray(ref)
    assert g.shape == r.shape, '{} shape {} != {}'.format(label, g.shape, r.shape)
    assert np.all(np.isfinite(g)), '{} has non-finite values'.format(label)
    assert np.allclose(g.astype(np.float64), r.astype(np.float64), rtol = rtol, atol = atol), \
        '{} max abs diff {:.3g}'.format(label, float(np.max(np.abs(g.astype(np.float64) - r.astype(np.float64)))) if g.size else 0.0)


# ------------------------------------------------------------------ activation references (section 4), math module only

SQRT2   = math.sqrt(2.0)
SQRT2PI = math.sqrt(2.0 * math.pi)


def phi(x):
    return (1.0 + math.erf(x / SQRT2)) / 2.0


def gelu_ref(x):
    return x * phi(x)


def gelu_grad_ref(x):
    return phi(x) + x * math.exp(-x * x / 2.0) / SQRT2PI


def sigmoid_ref(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def silu_ref(x):
    return x * sigmoid_ref(x)


def silu_grad_ref(x):
    s = sigmoid_ref(x)
    return s * (1.0 + x * (1.0 - s))


ACT_REF = {'gelu': (gelu_ref, gelu_grad_ref), 'silu': (silu_ref, silu_grad_ref), 'swish': (silu_ref, silu_grad_ref)}

GELU_MIN = -0.7518
SILU_MIN = -1.2785
SECTION8_POINTS = [0.0, 1e-8, -1e-8, 40.0, -40.0, 1000.0, -1000.0, GELU_MIN, SILU_MIN]


def pmap(fn, a):
    a = np.asarray(a)
    return np.array([fn(v) for v in a.astype(np.float64).ravel().tolist()], dtype = np.float64).reshape(a.shape)


def fd_elementwise(fn, x, h = 1e-6):
    """ central differences of an elementwise function (given as array -> array) """
    x = np.asarray(x, dtype = np.float64)
    return (np.asarray(fn(x + h), dtype = np.float64) - np.asarray(fn(x - h), dtype = np.float64)) / (2 * h)


# ------------------------------------------------------------------ finite differences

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


# ------------------------------------------------------------------ layer references (section 4), plain Python loops

def _rows(a):
    a = np.asarray(a, dtype = np.float64)
    return a.reshape(-1, a.shape[-1]).tolist(), a.shape


def ref_stats(kind, row, eps):
    """ (centre, scale, n) for one row: LayerNormalization mu, s = sqrt(v + eps); RMSNorm 0, r = sqrt(mean(x^2) + eps) """
    d = len(row)
    if kind == 'ln':
        mu = sum(row) / d
        v  = sum((t - mu) ** 2 for t in row) / d
        s  = math.sqrt(v + eps)
        return mu, s, [(t - mu) / s for t in row]
    r = math.sqrt(sum(t * t for t in row) / d + eps)
    return 0.0, r, [t / r for t in row]


def ref_forward(kind, x, gamma, beta, eps):
    rows, shape = _rows(x)
    out = []
    for row in rows:
        _, _, n = ref_stats(kind, row, eps)
        out.append([gamma[j] * n[j] + (beta[j] if kind == 'ln' else 0.0) for j in range(len(row))])
    return np.array(out, dtype = np.float64).reshape(shape)


def ref_backward(kind, x, g, gamma, eps):
    """ (dx, gamma.grad, beta.grad or None) of section 4 """
    rows, shape = _rows(x)
    grows, _    = _rows(g)
    d = shape[-1]
    dx, dgamma, dbeta = [], [0.0] * d, [0.0] * d
    for row, grow in zip(rows, grows):
        _, s, n = ref_stats(kind, row, eps)
        dn      = [grow[j] * gamma[j] for j in range(d)]
        mean_dn = sum(dn) / d
        mean_dnn = sum(dn[j] * n[j] for j in range(d)) / d
        if kind == 'ln':
            dx.append([(dn[j] - mean_dn - n[j] * mean_dnn) / s for j in range(d)])
        else:
            dx.append([(dn[j] - n[j] * mean_dnn) / s for j in range(d)])
        for j in range(d):
            dgamma[j] += grow[j] * n[j]
            dbeta[j]  += grow[j]
    return (np.array(dx, dtype = np.float64).reshape(shape), np.array(dgamma), np.array(dbeta) if kind == 'ln' else None)


# ------------------------------------------------------------------ layers

def layer_class(kind):
    from ztlearn.dl import layers
    return getattr(layers, CLASS_NAME[kind])


def make_layer(kind, shape, eps = None, name = None):
    """ the layer, built for the per-sample shape `shape`; named when `name` is given (before the build) """
    cls   = layer_class(kind)
    layer = cls() if eps is None else cls(eps = eps)
    if name is not None:
        layer.name = name
    layer.build(tuple(shape))
    return layer


def param_map(layer):
    return {p.name.split('/')[-1]: p for p in layer.parameters()}


def set_params(layer, gamma, beta = None):
    from ztlearn import backend as B
    pm = param_map(layer)
    pm['gamma'].value[...] = B.asarray(np.array(gamma), dtype = B.dtype(pm['gamma'].value))
    if beta is not None:
        pm['beta'].value[...] = B.asarray(np.array(beta), dtype = B.dtype(pm['beta'].value))


def random_gamma_beta(d, seed = 5):
    rng = np.random.RandomState(seed)
    return rng.uniform(0.5, 1.5, d), rng.uniform(-0.5, 0.5, d)


def shape_for_rank(rank, d):
    return {2: (3, d), 3: (2, 3, d), 4: (2, 2, 3, d)}[rank]


def gaussian(shape, seed = 3, scale = 1.0):
    return scale * np.random.RandomState(seed).randn(*shape)


def forward_cases(d = 5):
    """ (id, x) pairs: the cases of section 8 for the layer forward pass (rows over a last axis of size d, except 'd1') """
    rng = np.random.RandomState(21)
    base = rng.randn(4, d)
    zero_row = base.copy()
    zero_row[1] = 0.0
    const_row = base.copy()
    const_row[2] = 3.5
    return [('random',    base),
            ('batch1',    base[:1].copy()),
            ('zero-row',  zero_row),
            ('const-row', const_row),
            ('large-1e6', 1e6 * base),
            ('small-1e-6', 1e-6 * base),
            ('d1',        rng.uniform(0.5, 2.0, (4, 1)) * rng.choice([-1., 1.], (4, 1)))]


# ------------------------------------------------------------------ gradients through the engines

class DotObjective:
    """ loss = mean over the batch of sum(prediction * label) (the label array is the weight R): the gradient with respect to the
    predictions is R / N. Used to get the gradient of sum(forward(x) * R) through the engines of any mode. """

    def forward(self, predictions, labels):
        from ztlearn import backend as B
        n = predictions.shape[0]
        return B.sum(B.reshape(predictions * labels, (n, -1)), axis = 1)

    def backward(self, predictions, labels):
        return labels * (1.0 / predictions.shape[0])

    def accuracy(self, predictions, labels):
        return 0.0


def one_layer_model(layer, shape):
    from ztlearn.dl.models import Sequential
    model = Sequential(init_method = 'he_uniform')
    layer.input_shape = tuple(shape)
    model.add(layer)
    return model


def engine_grads(model, x, r, objective = None):
    """ (loss, {parameter name: gradient as numpy}) of the engine of the active mode for loss = mean_n sum(model(x) * r) """
    from ztlearn import backend as B
    from ztlearn.differentiation import get_engine
    engine = get_engine()
    loss, _ = engine.gradients(model, objective or DotObjective(), B.asarray(np.array(x), dtype = B.floatx()), B.asarray(np.array(r), dtype = B.floatx()))
    grads = {p.name: to_np(p.grad) for p in model.parameters() if p.trainable and p.grad is not None}
    for p in model.parameters():
        p.grad = None
    engine.release(model)
    return loss, grads


def manual_layer_pass(layer, x, r):
    """ forward (training) and hand-written backward: (output, input gradient, {short name: parameter gradient}) as numpy """
    from ztlearn import backend as B
    for p in layer.parameters():
        p.grad = None
    out = to_np(layer.forward(as_input(x), True))
    dx  = to_np(layer.backward(B.asarray(np.array(r), dtype = B.floatx())))
    pg  = {p.name.split('/')[-1]: (None if p.grad is None else to_np(p.grad)) for p in layer.parameters()}
    return out, dx, pg


def auto_layer_pass(layer, x, r, backend_name):
    """ the gradient of sum(forward(x) * r) with respect to the input and the parameters from the automatic engine of the backend:
    (output, input gradient, {short name: parameter gradient}) as numpy """
    from ztlearn import backend as B
    for p in layer.parameters():
        p.grad = None
    if backend_name == 'numpy':
        from ztlearn import autodiff
        params = layer.parameters()
        xv     = autodiff.Variable(np.array(x, dtype = np.dtype(B.floatx()), copy = True))
        with autodiff.record(params):
            out = layer.forward(xv, True)
            s   = B.sum(out * np.array(r, dtype = np.dtype(B.floatx())))
        autodiff.backward(s, list(params) + [xv])
        result = (to_np(out.value), to_np(xv.grad), {p.name.split('/')[-1]: to_np(p.grad) for p in params})
        for p in params:
            p.grad = None
        return result
    import torch
    params    = layer.parameters()
    originals = [p.value for p in params]
    try:
        for p in params:
            p.value = p.value.detach().clone().requires_grad_(True)
        xt  = torch.tensor(np.array(x), dtype = originals[0].dtype if originals else None).requires_grad_(True)
        out = layer.forward(xt, True)
        s   = (out * torch.tensor(np.array(r), dtype = out.dtype)).sum()
        grads = torch.autograd.grad(s, [xt] + [p.value for p in params])
        return (to_np(out), to_np(grads[0]), {p.name.split('/')[-1]: to_np(g) for p, g in zip(params, grads[1:])})
    finally:
        for p, v in zip(params, originals):
            p.value = v


def forbid_manual_backward(monkeypatch, model):
    """ the backward of every layer class of the model, of the activations and of the objectives raises """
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


def seeded_weights(params, seed, scale = 0.4):
    rng = np.random.RandomState(seed)
    return [scale * rng.uniform(-1., 1., tuple(p.value.shape)) for p in params]


def seed_params(params, seed, scale = 0.4):
    from ztlearn import backend as B
    for p, a in zip(params, seeded_weights(params, seed, scale)):
        p.value[...] = B.asarray(a, dtype = B.dtype(p.value))


def param_values(model):
    return {p.name: to_np(p.value) for p in model.parameters()}


def optimizer(lr = 0.01):
    from ztlearn.optimizers import register_opt
    return register_opt(optimizer_name = 'adam', lr = lr)


# ------------------------------------------------------------------ LayerNormalization1D records (AC-12), also used by gen_stored.py

def _encode(a):
    a = np.asarray(a)
    return {'dtype': a.dtype.name, 'shape': list(a.shape), 'hex': [float(v).hex() for v in a.ravel().tolist()]}


def decode(d):
    return np.array([float.fromhex(h) for h in d['hex']], dtype = d['dtype']).reshape(d['shape'])


LN1D_CASES = [('f64-2x4', 'float64', (2, 4)), ('f64-5x7', 'float64', (5, 7)), ('f32-3x6', 'float32', (3, 6)), ('f32-1x3', 'float32', (1, 3))]


def ln1d_records():
    """ forward output, input gradient and parameter gradients of LayerNormalization1D on the numpy backend, manual mode, for
    seeded parameters, inputs and output gradients. Only the public interface is used. """
    from ztlearn import backend as B
    from ztlearn.dl.layers import LayerNormalization1D
    B.set_backend('numpy')
    B.set_differentiation('manual')
    out = {}
    for cid, dtype, (n, d) in LN1D_CASES:
        B.set_floatx(dtype)
        layer = LayerNormalization1D()
        layer.build((d,))
        rng = np.random.RandomState(1000 + n * 10 + d)
        layer.gamma.value[...] = rng.uniform(0.5, 1.5, (d,)).astype(dtype)
        layer.beta.value[...]  = rng.uniform(-0.5, 0.5, (d,)).astype(dtype)
        x = rng.randn(n, d).astype(dtype)
        g = rng.randn(n, d).astype(dtype)
        y  = layer.forward(x.copy(), True)
        dx = layer.backward(g.copy())
        out[cid] = {'y': _encode(y), 'dx': _encode(dx), 'gamma': _encode(layer.gamma.grad), 'beta': _encode(layer.beta.grad)}
    return out
