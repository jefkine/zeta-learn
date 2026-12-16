# -*- coding: utf-8 -*-
"""Shared helpers of the FEAT-006 acceptance tests. Only the public interface of the library is used. numpy is used here to build
inputs, to compare and for finite differences (allowed in tests); the EXPECTED values come from Python's `math` module and plain
Python loops over lists (math.sin, math.cos, math.erf, math.fsum), or from the composition of section 4 written out with the separately
built layers that FEAT-003 and FEAT-005 pin (LayerNormalization, RMSNorm, MultiHeadAttention, Dense, Activation). torch is imported lazily.

The settings of the AC-12 / AC-13 task are the named constants below, so that they can be tuned before the lock."""

import math
import os
import subprocess
import sys
import zlib

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))

BACKENDS   = ['numpy', 'torch']
CONFIGS    = [('numpy', 'manual'), ('numpy', 'auto'), ('torch', 'manual'), ('torch', 'auto')]
CONFIG_IDS = ['-'.join(c) for c in CONFIGS]
DTYPES     = ['float32', 'float64']

CLASS_NAME = {'ff': 'FeedForward', 'block': 'TransformerBlock', 'rms': 'TransformerBlock', 'causal': 'TransformerBlock',
              'pemb': 'PositionalEmbedding', 'penc': 'PositionalEncoding'}
KINDS      = list(CLASS_NAME)
NEW_CLASSES = ['FeedForward', 'TransformerBlock', 'PositionalEmbedding', 'PositionalEncoding']

# ------------------------------------------------------------------ AC-12 / AC-13: the model and the task (tunable before the lock)
# task: output the input sequence reversed, y[t] = x[SEQ - 1 - t]; tokens uniform over VOCAB; a model of Embedding, a positional
# layer, BLOCKS x TransformerBlock(HEADS) (not causal) and Dense(VOCAB), loss 'scce' (integer labels), adam, float64.
VOCAB, SEQ, EMB, HEADS, BLOCKS = 6, 6, 16, 2, 2
TRAIN_N, EVAL_N                = 512, 256
TRAIN_SEED, EVAL_SEED          = 71, 72
EPOCHS, BATCH, LR              = 12, 32, 0.01
MODEL_SEED, SHUFFLE_SEED       = 41, 5
ACCURACY_MIN                   = 0.9    # held-out accuracy a correct implementation reaches, with either positional layer
CONTROL_ACCURACY_MAX           = 0.75   # held-out accuracy the same model WITHOUT a positional layer stays below


def run(cmd, timeout = 6000, extra_env = None, drop_env = ('ZTLEARN_BACKEND', 'ZTLEARN_DIFF', 'PYTHONHASHSEED'), cwd = None):
    env = {k: v for k, v in os.environ.items() if k not in drop_env}
    env['PYTHONPATH'] = os.pathsep.join([ROOT, env.get('PYTHONPATH', '')])
    env['MPLBACKEND'] = 'Agg'
    env.update(extra_env or {})
    return subprocess.run(cmd, capture_output = True, text = True, env = env, cwd = cwd or ROOT, timeout = timeout)


def pytest_cmd(targets, extra = ()):
    return [sys.executable, '-m', 'pytest'] + list(targets) + ['-q', '-p', 'no:cacheprovider'] + list(extra)


# ------------------------------------------------------------------ configuration and conversion

def need(backend_name):
    if backend_name == 'torch':
        pytest.importorskip('torch')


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


def as_input(a):
    from ztlearn import backend as B
    return B.asarray(np.array(a, copy = True), dtype = B.floatx())


def is_plain(a):
    from ztlearn import autodiff
    if isinstance(a, autodiff.Variable):
        return False
    if isinstance(a, np.ndarray):
        return True
    if hasattr(a, 'detach') and hasattr(a, 'requires_grad'):
        return (not a.requires_grad) and a.grad_fn is None
    return False


def assert_close(got, ref, atol, label = '', rtol = 0.0):
    g, r = to_np(got), np.asarray(ref)
    assert g.shape == r.shape, '{} shape {} != {}'.format(label, g.shape, r.shape)
    assert np.all(np.isfinite(g)), '{} has non-finite values'.format(label)
    assert np.allclose(g.astype(np.float64), r.astype(np.float64), rtol = rtol, atol = atol), \
        '{} max abs diff {:.3g}'.format(label, float(np.max(np.abs(g.astype(np.float64) - r.astype(np.float64)))) if g.size else 0.0)


def gaussian(shape, seed = 3, scale = 1.0):
    return scale * np.random.RandomState(seed).randn(*shape)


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


# ------------------------------------------------------------------ plain-Python references (section 4)

def mm(a, b):
    """ product of two lists of lists, every entry summed exactly """
    bt = list(zip(*b))
    return [[math.fsum(x * y for x, y in zip(row, col)) for col in bt] for row in a]


def rows_of(x):
    x = np.asarray(x, dtype = np.float64)
    return x.reshape(-1, x.shape[-1]).tolist(), x.shape


def dense_forward_ref(x, w, b):
    """ y = x @ w + b over the last axis of x """
    rows, shape = rows_of(x)
    bl  = np.asarray(b, dtype = np.float64).reshape(-1).tolist()
    out = mm(rows, np.asarray(w, dtype = np.float64).tolist())
    return np.array([[v + bl[u] for u, v in enumerate(r)] for r in out], dtype = np.float64).reshape(shape[:-1] + (len(bl),))


def act_ref(name, a):
    """ elementwise activation by Python's math module: exact gelu x * Phi(x), relu, silu x / (1 + exp(-x)), tanh """
    f = {'gelu': lambda v: v * 0.5 * (1.0 + math.erf(v / math.sqrt(2.0))),
         'relu': lambda v: v if v > 0.0 else 0.0,
         'silu': lambda v: v / (1.0 + math.exp(-v)),
         'tanh': math.tanh}[name]
    a = np.asarray(a, dtype = np.float64)
    return np.array([f(v) for v in a.reshape(-1).tolist()], dtype = np.float64).reshape(a.shape)


ACTIVATIONS = ['gelu', 'relu', 'silu', 'tanh']


def ff_ref(x, p, activation = 'gelu', prefix = ''):
    """ y = output(activation(hidden(x))); p holds '<prefix>hidden/weights' ... as float64 arrays """
    h = dense_forward_ref(x, p[prefix + 'hidden/weights'], p[prefix + 'hidden/bias'])
    return dense_forward_ref(act_ref(activation, h), p[prefix + 'output/weights'], p[prefix + 'output/bias'])


def pe_table(length, features):
    """ P[t, 2i] = sin(t / 10000^(2i / D)), P[t, 2i + 1] = cos(t / 10000^(2i / D)); for odd D the last column (index D - 1, even) is a sine """
    out = []
    for t in range(length):
        row = []
        for c in range(features):
            angle = t / (10000.0 ** ((c - c % 2) / features))
            row.append(math.sin(angle) if c % 2 == 0 else math.cos(angle))
        out.append(row)
    return np.array(out, dtype = np.float64).reshape(length, features)


def norm_ref(x, p, prefix, kind):
    """ LayerNormalization (eps 1e-5): gamma * (x - mu) / sqrt(var + eps) + beta; RMSNorm (eps 1e-6): gamma * x / sqrt(mean(x^2) + eps) """
    rows, shape = rows_of(x)
    gamma = np.asarray(p[prefix + 'gamma'], dtype = np.float64).reshape(-1).tolist()
    out = []
    for r in rows:
        n = len(r)
        if kind == 'layer':
            beta = np.asarray(p[prefix + 'beta'], dtype = np.float64).reshape(-1).tolist()
            mu   = math.fsum(r) / n
            var  = math.fsum((v - mu) ** 2 for v in r) / n
            out.append([gamma[i] * ((v - mu) / math.sqrt(var + 1e-5)) + beta[i] for i, v in enumerate(r)])
        else:
            rms = math.sqrt(math.fsum(v * v for v in r) / n + 1e-6)
            out.append([gamma[i] * (v / rms) for i, v in enumerate(r)])
    return np.array(out, dtype = np.float64).reshape(shape)


def head_forward(Q, K, V, causal):
    """ one head, Q, K, V of shape (N, T, d): softmax of Q K^T / sqrt(d) over the allowed positions (max taken out), times V """
    N, T, d = Q.shape
    q, k, v = Q.tolist(), K.tolist(), V.tolist()
    scale   = math.sqrt(d)
    A = [[[0.0] * T for _ in range(T)] for _ in range(N)]
    O = [[[0.0] * d for _ in range(T)] for _ in range(N)]
    for n in range(N):
        for i in range(T):
            allowed = list(range(i + 1)) if causal else list(range(T))
            s = {j: math.fsum(q[n][i][f] * k[n][j][f] for f in range(d)) / scale for j in allowed}
            m = max(s.values())
            e = {j: math.exp(s[j] - m) for j in allowed}
            z = math.fsum(e.values())
            for j in allowed:
                A[n][i][j] = e[j] / z
            for f in range(d):
                O[n][i][f] = math.fsum(A[n][i][j] * v[n][j][f] for j in range(T))
    return np.array(A, dtype = np.float64), np.array(O, dtype = np.float64)


def mha_ref(x, p, prefix, heads, causal):
    """ (output, weights (N, h, T, T)) of MultiHeadAttention by loops """
    proj = lambda name, a: dense_forward_ref(a, p[prefix + name + '/weights'], p[prefix + name + '/bias'])
    Q, K, V = proj('query', x), proj('key', x), proj('value', x)
    d  = Q.shape[-1] // heads
    As, Os = [], []
    for k in range(heads):
        s = slice(k * d, (k + 1) * d)
        A, O = head_forward(Q[..., s], K[..., s], V[..., s], causal)
        As.append(A)
        Os.append(O)
    return proj('output', np.concatenate(Os, axis = -1)), np.stack(As, axis = 1)


def loop_block(p, x, heads, causal = False, normalization = 'layer', activation = 'gelu'):
    """ the whole block of section 4 by Python loops, no library layer: a = x + attention(norm_1(x)), y = a + feed_forward(norm_2(a)) """
    x = np.asarray(x, dtype = np.float64)
    h, _ = mha_ref(norm_ref(x, p, 'norm_1/', normalization), p, 'attention/', heads, causal)
    a = x + h
    return a + ff_ref(norm_ref(a, p, 'norm_2/', normalization), p, activation, 'feed_forward/')


# ------------------------------------------------------------------ layers

def layer_class(kind):
    from ztlearn.dl import layers
    return getattr(layers, CLASS_NAME[kind])


def construct(kind, heads = 2, units = None, dropout = 0.0, activation = 'gelu', max_length = None):
    """ the layer of a kind: 'ff', 'block' (layer norm), 'rms' (RMSNorm), 'causal' (layer norm, causal), 'pemb', 'penc' """
    from ztlearn.dl import layers
    if kind == 'ff':
        return layers.FeedForward(units = units, activation = activation)
    if kind in ('block', 'rms', 'causal'):
        return layers.TransformerBlock(heads, units = units, activation = activation, dropout = dropout, causal = (kind == 'causal'),
                                       normalization = 'rms' if kind == 'rms' else 'layer')
    if kind == 'pemb':
        return layers.PositionalEmbedding(max_length = max_length)
    return layers.PositionalEncoding()


def short(layer, p):
    """ 'attention/query/weights' from 'lyr/attention/query/weights' """
    return p.name[len(layer.name) + 1:]


def seed_layer(layer, seed = 7, scale = 0.6):
    """ every parameter of the layer (biases and gains too) gets seeded numpy values keyed by its short name (gains are 1 + uniform):
    the same on every backend """
    from ztlearn import backend as B
    for p in layer.parameters():
        name = short(layer, p)
        rng  = np.random.RandomState((seed * 7919 + zlib.crc32(name.encode())) % (2 ** 32))
        a    = rng.uniform(-scale, scale, tuple(p.value.shape))
        if name.endswith('gamma'):
            a = a + 1.0
        p.value[...] = B.asarray(a, dtype = B.dtype(p.value))


def make_layer(kind, d_model = 4, built_len = 6, seed = 7, name = 'lyr', scale = 0.6, **kwargs):
    layer = construct(kind, **kwargs)
    layer.name = name
    layer.build((built_len, d_model))
    seed_layer(layer, seed, scale)
    return layer


def param_arrays(layer):
    return {short(layer, p): to_np(p.value).astype(np.float64) for p in layer.parameters()}


def grad_arrays(layer):
    return {short(layer, p): (None if p.grad is None else to_np(p.grad)) for p in layer.parameters()}


def forward_np(layer, x, training = True):
    return to_np(layer.forward(as_input(x), training))


def manual_pass(layer, x, r):
    """ forward (training) and hand-written backward: (output, input gradient, {short name: parameter gradient}) as numpy """
    for p in layer.parameters():
        p.grad = None
    out = to_np(layer.forward(as_input(x), True))
    dx  = to_np(layer.backward(as_input(r)))
    return out, dx, grad_arrays(layer)


def auto_pass(layer, x, r, backend_name):
    """ gradient of sum(forward(x) * r) with respect to the input and the parameters from the automatic engine of the backend (the numpy
    tape, torch.autograd): (output, input gradient, {short name: parameter gradient}) as numpy """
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
        result = (to_np(out.value), to_np(xv.grad), {short(layer, p): (None if p.grad is None else to_np(p.grad)) for p in params})
        for p in params:
            p.grad = None
        return result
    import torch
    dtype     = getattr(torch, B.floatx())
    params    = layer.parameters()
    originals = [p.value for p in params]
    try:
        for p in params:
            p.value = p.value.detach().clone().requires_grad_(True)
        xt    = torch.tensor(np.array(x), dtype = dtype).requires_grad_(True)
        out   = layer.forward(xt, True)
        s     = (out * torch.tensor(np.array(r), dtype = out.dtype)).sum()
        grads = torch.autograd.grad(s, [xt] + [p.value for p in params], allow_unused = True)
        return (to_np(out), to_np(grads[0]),
                {short(layer, p): (None if g is None else to_np(g)) for p, g in zip(params, grads[1:])})
    finally:
        for p, v in zip(params, originals):
            p.value = v


def pass_for(mode, layer, x, r, backend_name):
    return manual_pass(layer, x, r) if mode == 'manual' else auto_pass(layer, x, r, backend_name)


def fd_check(layer, x, r, dx, pg, atol = 1e-6, forward = None):
    """ dx and every parameter gradient against central differences of sum(forward(x) * r) (numpy, manual, float64) """
    forward = forward or (lambda v: forward_np(layer, v))
    f = lambda v: float(np.sum(forward(v) * r))
    assert_close(dx, fd_grad(f, x), atol, 'dx vs finite differences')
    for p in layer.parameters():
        original = to_np(p.value)

        def probe(v, p = p):
            p.value[...] = v
            return f(x)

        num = fd_grad(probe, original)
        p.value[...] = original
        assert_close(pg[short(layer, p)], num, atol, p.name + ' vs finite differences')


# ------------------------------------------------------------------ the block as a composition of separately built layers

def composition(p, x, heads, causal = False, normalization = 'layer', activation = 'gelu', masks = None):
    """ y = a + drop_2(feed_forward(norm_2(a))), a = x + drop_1(attention(norm_1(x))) written out with separately built library layers
    (LayerNormalization or RMSNorm, MultiHeadAttention, Dense, Activation, Dense) that get the parameters of `p` (float64 arrays keyed
    'norm_1/gamma', 'attention/query/weights', 'feed_forward/hidden/bias', ...), computed in float64 whatever floatx is. `masks` is None
    or two arrays (drop_i(h) = h * mask_i). Returns a float64 numpy array """
    from ztlearn import backend as B
    from ztlearn.dl.layers import LayerNormalization, RMSNorm, MultiHeadAttention, Dense, Activation
    x = np.asarray(x, dtype = np.float64)
    before = B.floatx()
    B.set_floatx('float64')
    try:
        shape = tuple(x.shape[1:])
        units = np.asarray(p['feed_forward/hidden/weights']).shape[1]
        feats = shape[-1]

        def put(parameter, array):
            parameter.value[...] = B.asarray(np.asarray(array, dtype = np.float64), dtype = 'float64')

        norms = []
        for tag in ('norm_1', 'norm_2'):
            n = LayerNormalization() if normalization == 'layer' else RMSNorm()
            n.build(shape)
            put(n.gamma, p[tag + '/gamma'])
            if normalization == 'layer':
                put(n.beta, p[tag + '/beta'])
            norms.append(n)
        att = MultiHeadAttention(heads, causal = causal)
        att.build(shape)
        for s in att.sublayers():
            part = s.name.split('/')[-1]
            put(s.weights, p['attention/' + part + '/weights'])
            put(s.bias,    p['attention/' + part + '/bias'])
        hidden, out = Dense(units), Dense(feats)
        hidden.build(shape)
        out.build(shape[:-1] + (units,))
        put(hidden.weights, p['feed_forward/hidden/weights'])
        put(hidden.bias,    p['feed_forward/hidden/bias'])
        put(out.weights,    p['feed_forward/output/weights'])
        put(out.bias,       p['feed_forward/output/bias'])
        act = Activation(activation)

        xb = B.asarray(x, dtype = 'float64')
        h  = att.forward(norms[0].forward(xb, True), True)
        if masks is not None:
            h = h * B.asarray(np.asarray(masks[0], dtype = np.float64), dtype = 'float64')
        a = xb + h
        h = out.forward(act.forward(hidden.forward(norms[1].forward(a, True), True), True), True)
        if masks is not None:
            h = h * B.asarray(np.asarray(masks[1], dtype = np.float64), dtype = 'float64')
        return to_np(a + h).astype(np.float64)
    finally:
        B.set_floatx(before)


def masks_of(block):
    """ the masks drawn by the two Dropout sublayers in the last forward pass, as numpy arrays (dropout_1, dropout_2) """
    subs = {s.name.split('/')[-1]: s for s in block.sublayers()}
    return [to_np(subs['dropout_1'].mask), to_np(subs['dropout_2'].mask)]


def fd_check_composition(layer, x, r, dx, pg, masks, heads, causal, normalization, activation, atol = 1e-6):
    """ dx and every parameter gradient of the block against central differences of sum(composition(...) * r) with the masks held fixed """
    base = param_arrays(layer)
    f = lambda p, v: float(np.sum(composition(p, v, heads, causal, normalization, activation, masks) * r))
    assert_close(dx, fd_grad(lambda v: f(base, v), x), atol, 'dx vs finite differences of the masked composition')
    for name in base:
        def probe(v, name = name):
            q = dict(base)
            q[name] = v
            return f(q, x)

        assert_close(pg[name], fd_grad(probe, base[name]), atol, name + ' vs finite differences of the masked composition')


# ------------------------------------------------------------------ engines and models

class DotObjective:
    """ loss = mean over the batch of sum(prediction * label): the gradient with respect to the predictions is R / N. """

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


def engine_grads(model, x, y, objective = None, label_dtype = None):
    """ (loss, {parameter name: gradient as numpy}) of the engine of the active mode for one batch """
    from ztlearn import backend as B
    from ztlearn.differentiation import get_engine
    engine = get_engine()
    objective = objective or model.objective
    data  = B.asarray(np.array(x), dtype = B.floatx())
    label = B.asarray(np.array(y), dtype = label_dtype or B.floatx())
    loss, _ = engine.gradients(model, objective, data, label)
    grads = {p.name: to_np(p.grad) for p in model.parameters() if p.trainable and p.grad is not None}
    for p in model.parameters():
        p.grad = None
    engine.release(model)
    return loss, grads


def forbid_manual_backward(monkeypatch, model):
    """ the backward of every layer class of the model (nested layers included), of the activations and of the objectives raises """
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
    for cls in set(ObjectiveFunction._functions.values()):
        for attr in ('derivative', 'backward'):
            if attr in cls.__dict__:
                monkeypatch.setattr(cls, attr, raiser)


def optimizer(lr = 0.01, name = 'adam'):
    from ztlearn.optimizers import register_opt
    return register_opt(optimizer_name = name, lr = lr)


def param_values(model):
    return {p.name: to_np(p.value) for p in model.parameters()}


def find(model, name):
    for layer in model.all_layers():
        if layer.name == name:
            return layer
    raise AssertionError('no layer named {} in {}'.format(name, [l.name for l in model.all_layers()]))


def seed_model(model, seed = MODEL_SEED):
    """ every parameter from a seeded numpy generator keyed by its name: gains ones, shifts and biases zeros, the token and position
    tables standard normal, other weights Glorot uniform """
    from ztlearn import backend as B
    for p in model.parameters():
        shape = tuple(p.value.shape)
        if p.name.endswith('/gamma'):
            a = np.ones(shape)
        elif p.name.endswith('/beta') or p.name.endswith('/bias'):
            a = np.zeros(shape)
        else:
            rng = np.random.RandomState((seed * 7919 + zlib.crc32(p.name.encode())) % (2 ** 32))
            if p.name.startswith('embedding') or p.name.startswith('positionalembedding'):
                a = rng.randn(*shape)
            else:
                limit = math.sqrt(6.0 / (shape[0] + shape[1]))
                a = rng.uniform(-limit, limit, shape)
        p.value[...] = B.asarray(a, dtype = B.dtype(p.value))


def reverse_data(n, seed):
    """ (tokens int64 (n, SEQ), labels int64 (n, SEQ)): the label at position t is the token at position SEQ - 1 - t """
    x = np.random.RandomState(seed).randint(0, VOCAB, (n, SEQ)).astype(np.int64)
    return x, x[:, ::-1].copy()


def lm_layers(position = 'pemb', blocks = BLOCKS, dropout = 0.0):
    """ Embedding, the positional layer ('pemb', 'penc' or None for the control), `blocks` TransformerBlock(HEADS), Dense(VOCAB) """
    from ztlearn.dl.layers import Embedding, TransformerBlock, Dense
    out = [Embedding(VOCAB, EMB, input_length = SEQ)]
    if position is not None:
        out.append(construct(position))
    out += [TransformerBlock(HEADS, dropout = dropout) for _ in range(blocks)]
    out.append(Dense(VOCAB))
    return out


def lm_model(position = 'pemb', lr = LR, seed = MODEL_SEED, blocks = BLOCKS, dropout = 0.0, init_method = 'he_uniform'):
    from ztlearn.dl.models import Sequential
    model = Sequential(init_method = init_method)
    for layer in lm_layers(position, blocks, dropout):
        model.add(layer)
    model.compile(loss = 'scce', optimizer = optimizer(lr))
    seed_model(model, seed)
    return model


def train_lm(model, epochs = EPOCHS):
    """ train_on_batch over fixed shuffles of the training set; returns the mean batch loss of each epoch """
    x, y   = reverse_data(TRAIN_N, TRAIN_SEED)
    losses = []
    num    = 0
    for ep in range(epochs):
        order = np.random.RandomState(SHUFFLE_SEED * 1000 + ep).permutation(TRAIN_N)
        total = []
        for i in range(0, TRAIN_N, BATCH):
            idx = order[i:i + BATCH]
            num += 1
            loss, _ = model.train_on_batch(x[idx], y[idx], epoch_num = ep, batch_num = num, batch_size = BATCH)
            total.append(float(loss))
        losses.append(sum(total) / len(total))
    return losses


def lm_accuracy(model, x, y):
    pred = to_np(model.predict(x))
    assert pred.shape == x.shape + (VOCAB,), pred.shape
    return float(np.mean(np.argmax(pred, axis = -1) == y))
