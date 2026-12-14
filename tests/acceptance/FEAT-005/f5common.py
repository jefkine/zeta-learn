# -*- coding: utf-8 -*-
"""Shared helpers of the FEAT-005 acceptance tests. Only the public interface of the library is used. numpy is used here to build
inputs, to compare and for finite differences (allowed in tests); the EXPECTED values come from Python's `math` module and plain
Python loops over lists (max-shifted softmax over the allowed positions, math.fsum), never from a numpy or torch attention or
matmul function. torch is imported lazily."""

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
KINDS      = ['attn', 'mha']
CLASS_NAME = {'attn': 'Attention', 'mha': 'MultiHeadAttention'}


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


def as_input(a):
    from ztlearn import backend as B
    return B.asarray(np.array(a, copy = True), dtype = B.floatx())


def is_plain(a):
    """ an untraced array: a numpy array that is not a Variable, or a tensor with no graph """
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


def tr(a):
    return [list(r) for r in zip(*a)]


def rows_of(x):
    x = np.asarray(x, dtype = np.float64)
    return x.reshape(-1, x.shape[-1]).tolist(), x.shape


def dense_forward_ref(x, w, b):
    """ y = x @ w + b over the last axis of x """
    rows, shape = rows_of(x)
    bl  = np.asarray(b, dtype = np.float64).reshape(-1).tolist()
    out = mm(rows, np.asarray(w, dtype = np.float64).tolist())
    return np.array([[v + bl[u] for u, v in enumerate(r)] for r in out], dtype = np.float64).reshape(shape[:-1] + (len(bl),))


def dense_backward_ref(x, g, w):
    """ (input gradient, weights.grad, bias.grad) of section 4: X^T G, column sums of G, g @ w^T, with the leading axes flattened """
    xr, xshape = rows_of(x)
    gr, _      = rows_of(g)
    wl = np.asarray(w, dtype = np.float64).tolist()
    dx = mm(gr, tr(wl))
    dw = mm(tr(xr), gr)
    db = [math.fsum(col) for col in zip(*gr)]
    return (np.array(dx, dtype = np.float64).reshape(xshape), np.array(dw, dtype = np.float64), np.array(db, dtype = np.float64).reshape(1, -1))


def head_forward(Q, K, V, causal):
    """ one head: Q, K, V of shape (N, T, d) -> (A of shape (N, T, T), O of shape (N, T, d)); the softmax of each row is taken over the
    allowed positions only, with the maximum taken out; the other weights are 0 """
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


def head_backward(Q, K, V, A, G):
    """ section 4: dV = A^T g, dA = g V^T, dS = A * (dA - sum(dA * A)), dQ = dS K / sqrt(d), dK = dS^T Q / sqrt(d) """
    N, T, d = Q.shape
    q, k, v, a, g = Q.tolist(), K.tolist(), V.tolist(), A.tolist(), G.tolist()
    scale = math.sqrt(d)
    dQ = [[[0.0] * d for _ in range(T)] for _ in range(N)]
    dK = [[[0.0] * d for _ in range(T)] for _ in range(N)]
    dV = [[[0.0] * d for _ in range(T)] for _ in range(N)]
    for n in range(N):
        dA = [[math.fsum(g[n][i][f] * v[n][j][f] for f in range(d)) for j in range(T)] for i in range(T)]
        dS = []
        for i in range(T):
            inner = math.fsum(dA[i][j] * a[n][i][j] for j in range(T))
            dS.append([a[n][i][j] * (dA[i][j] - inner) for j in range(T)])
        for j in range(T):
            for f in range(d):
                dV[n][j][f] = math.fsum(a[n][i][j] * g[n][i][f] for i in range(T))
                dK[n][j][f] = math.fsum(dS[i][j] * q[n][i][f] for i in range(T)) / scale
        for i in range(T):
            for f in range(d):
                dQ[n][i][f] = math.fsum(dS[i][j] * k[n][j][f] for j in range(T)) / scale
    return tuple(np.array(z, dtype = np.float64) for z in (dQ, dK, dV))


class Ref:
    """ the loop reference of Attention (kind 'attn') and MultiHeadAttention (kind 'mha') for given parameter arrays.
    params: 'query/weights', 'query/bias', ... as float64 numpy arrays """

    def __init__(self, kind, params, heads = 1, causal = False):
        self.kind, self.p, self.heads, self.causal = kind, params, (heads if kind == 'mha' else 1), causal

    def proj(self, name, x):
        return dense_forward_ref(x, self.p[name + '/weights'], self.p[name + '/bias'])

    def parts(self, x):
        Q, K, V = (self.proj(n, x) for n in ('query', 'key', 'value'))
        d  = Q.shape[-1] // self.heads
        sl = [slice(k * d, (k + 1) * d) for k in range(self.heads)]
        return Q, K, V, sl

    def forward(self, x):
        """ (y, attention weights): weights (N, T, T) for kind 'attn', (N, h, T, T) for 'mha' """
        Q, K, V, sl = self.parts(x)
        As, Os = [], []
        for s in sl:
            A, O = head_forward(Q[..., s], K[..., s], V[..., s], self.causal)
            As.append(A)
            Os.append(O)
        joined = np.concatenate(Os, axis = -1)
        if self.kind == 'attn':
            return joined, As[0]
        return self.proj('output', joined), np.stack(As, axis = 1)

    def backward(self, x, g):
        """ (input gradient, {name: parameter gradient}) of sum(y * g) with the sums over batch and positions """
        Q, K, V, sl = self.parts(x)
        As, Os = [], []
        for s in sl:
            A, O = head_forward(Q[..., s], K[..., s], V[..., s], self.causal)
            As.append(A)
            Os.append(O)
        grads = {}
        if self.kind == 'mha':
            joined = np.concatenate(Os, axis = -1)
            dH, grads['output/weights'], grads['output/bias'] = dense_backward_ref(joined, g, self.p['output/weights'])
        else:
            dH = np.asarray(g, dtype = np.float64)
        dQ, dK, dV = np.zeros_like(Q), np.zeros_like(K), np.zeros_like(V)
        for s, A in zip(sl, As):
            q, k, v = head_backward(Q[..., s], K[..., s], V[..., s], A, dH[..., s])
            dQ[..., s], dK[..., s], dV[..., s] = q, k, v
        dx = None
        for name, d in (('query', dQ), ('key', dK), ('value', dV)):
            part, grads[name + '/weights'], grads[name + '/bias'] = dense_backward_ref(x, d, self.p[name + '/weights'])
            dx = part if dx is None else dx + part
        return dx, grads


# ------------------------------------------------------------------ layers

def layer_class(kind):
    from ztlearn.dl import layers
    return getattr(layers, CLASS_NAME[kind])


def short(p):
    """ 'query/weights' from 'attention_1/query/weights' """
    return '/'.join(p.name.split('/')[-2:])


def seed_layer(layer, seed = 7, scale = 0.8):
    """ every parameter of the layer (biases too) gets seeded numpy values keyed by its short name: the same on every backend """
    from ztlearn import backend as B
    for p in layer.parameters():
        rng = np.random.RandomState((seed * 7919 + zlib.crc32(short(p).encode())) % (2 ** 32))
        p.value[...] = B.asarray(rng.uniform(-scale, scale, tuple(p.value.shape)), dtype = B.dtype(p.value))


def make_layer(kind, d_model = 4, built_len = 6, heads = 2, units = None, causal = False, name = None, seed = 7, scale = 0.8):
    cls   = layer_class(kind)
    layer = cls(units = units, causal = causal) if kind == 'attn' else cls(heads, causal = causal)
    if name is not None:
        layer.name = name
    layer.build((built_len, d_model))
    seed_layer(layer, seed, scale)
    return layer


def param_arrays(layer):
    return {short(p): to_np(p.value).astype(np.float64) for p in layer.parameters()}


def ref_for(layer, kind, heads = 2, causal = False):
    return Ref(kind, param_arrays(layer), heads, causal)


def grad_arrays(layer):
    return {short(p): (None if p.grad is None else to_np(p.grad)) for p in layer.parameters()}


def forward_np(layer, x):
    return to_np(layer.forward(as_input(x), True))


def manual_pass(layer, x, r):
    """ forward (training) and hand-written backward: (output, input gradient, {short name: parameter gradient}) as numpy """
    for p in layer.parameters():
        p.grad = None
    out = to_np(layer.forward(as_input(x), True))
    dx  = to_np(layer.backward(as_input(r)))
    return out, dx, grad_arrays(layer)


def auto_pass(layer, x, r, backend_name):
    """ gradient of sum(forward(x) * r) with respect to the input and the parameters from the automatic engine of the backend
    (the numpy tape, torch.autograd): (output, input gradient, {short name: parameter gradient}) as numpy """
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
        result = (to_np(out.value), to_np(xv.grad), {short(p): to_np(p.grad) for p in params})
        for p in params:
            p.grad = None
        return result
    import torch
    params    = layer.parameters()
    originals = [p.value for p in params]
    try:
        for p in params:
            p.value = p.value.detach().clone().requires_grad_(True)
        xt    = torch.tensor(np.array(x), dtype = originals[0].dtype).requires_grad_(True)
        out   = layer.forward(xt, True)
        s     = (out * torch.tensor(np.array(r), dtype = out.dtype)).sum()
        grads = torch.autograd.grad(s, [xt] + [p.value for p in params])
        return (to_np(out), to_np(grads[0]), {short(p): to_np(g) for p, g in zip(params, grads[1:])})
    finally:
        for p, v in zip(params, originals):
            p.value = v


def pass_for(mode, layer, x, r, backend_name):
    return manual_pass(layer, x, r) if mode == 'manual' else auto_pass(layer, x, r, backend_name)


# ------------------------------------------------------------------ engines and models

class DotObjective:
    """ loss = mean over the batch of sum(prediction * label): the gradient with respect to the predictions is R / N. Gives the gradient
    of sum(forward(x) * R) / N through the engines of any mode. """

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


# ------------------------------------------------------------------ the model and the task of AC-12 / AC-13

VOCAB, SEQ, EMB, FF, MARK = 6, 8, 16, 32, 5
TRAIN_N, EVAL_N          = 256, 128
EPOCHS, BATCH, LR        = 20, 32, 0.01


def task_data(n, seed):
    """ n sequences of SEQ tokens drawn uniformly from 0..VOCAB-1; the label at position t is 1 when the marked token (MARK) occurs at
    any position up to t, else 0. Returns (tokens int64 (n, SEQ), labels int64 (n, SEQ)). """
    x = np.random.RandomState(seed).randint(0, VOCAB, (n, SEQ)).astype(np.int64)
    y = (np.cumsum(x == MARK, axis = 1) > 0).astype(np.int64)
    return x, y


def one_position_best(x, y):
    """ the best accuracy a rule that looks at ONE position reaches on (x, y), computed here: for every target position t, the best
    source position s and the best table from the token at s to the label at t (each token gets the majority label), fitted on the data
    it is scored on (so it is an upper bound); the mean over the target positions """
    n, length = x.shape
    total = 0.0
    for t in range(length):
        best = 0
        for s in range(length):
            hits = 0
            for token in range(VOCAB):
                labels = [int(y[i, t]) for i in range(n) if x[i, s] == token]
                hits  += max(labels.count(0), labels.count(1)) if labels else 0
            best = max(best, hits)
        total += best / n
    return total / length


def lm_layers(attention = 'mha'):
    from ztlearn.dl.layers import Embedding, Residual, LayerNormalization, MultiHeadAttention, Attention, Dense
    att = MultiHeadAttention(2, causal = True) if attention == 'mha' else Attention(causal = True)
    return [Embedding(VOCAB, EMB, input_length = SEQ),
            Residual(LayerNormalization(), att),
            Residual(LayerNormalization(), Dense(FF, activation = 'gelu'), Dense(EMB)),
            Dense(2)]


def seed_model(model, seed = 41):
    """ every parameter from a seeded numpy generator keyed by its name: gamma ones, beta and biases zeros, the embedding standard
    normal, other weights Glorot uniform """
    from ztlearn import backend as B
    for p in model.parameters():
        shape = tuple(p.value.shape)
        if p.name.endswith('/gamma'):
            a = np.ones(shape)
        elif p.name.endswith('/beta') or p.name.endswith('/bias'):
            a = np.zeros(shape)
        else:
            rng = np.random.RandomState((seed * 7919 + zlib.crc32(p.name.encode())) % (2 ** 32))
            if p.name.startswith('embedding'):
                a = rng.randn(*shape)
            else:
                limit = math.sqrt(6.0 / (shape[0] + shape[1]))
                a = rng.uniform(-limit, limit, shape)
        p.value[...] = B.asarray(a, dtype = B.dtype(p.value))


def lm_model(attention = 'mha', lr = LR, seed = 41, init_method = 'he_uniform'):
    from ztlearn.dl.models import Sequential
    model = Sequential(init_method = init_method)
    for layer in lm_layers(attention):
        model.add(layer)
    model.compile(loss = 'scce', optimizer = optimizer(lr))
    seed_model(model, seed)
    return model


def train_lm(model, epochs = EPOCHS, seed = 5):
    """ train_on_batch over fixed shuffles of the training set; returns the mean batch loss of each epoch """
    x, y   = task_data(TRAIN_N, 71)
    losses = []
    num    = 0
    for ep in range(epochs):
        order = np.random.RandomState(seed * 1000 + ep).permutation(TRAIN_N)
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
    assert pred.shape == x.shape + (2,), pred.shape
    return float(np.mean(np.argmax(pred, axis = -1) == y))


# ------------------------------------------------------------------ records of Dense on 2-D input (AC-03), also used by gen_stored.py

def encode(a):
    a = np.asarray(a)
    return {'dtype': a.dtype.name, 'shape': list(a.shape), 'hex': [float(v).hex() for v in a.astype(np.float64).ravel().tolist()]}


def decode(d):
    return np.array([float.fromhex(h) for h in d['hex']], dtype = d['dtype']).reshape(d['shape'])


DENSE_CASES = [('f64-5x4x3', 'float64', 5, 4, 3), ('f32-5x4x3', 'float32', 5, 4, 3), ('f64-32x16x8', 'float64', 32, 16, 8),
               ('f32-32x16x8', 'float32', 32, 16, 8), ('f32-1x4x3', 'float32', 1, 4, 3)]


def dense_records(configs = None):
    """ for each (backend, mode) of `configs` (default all four; a configuration that cannot be selected is left out): the forward
    output, input gradient and both parameter gradients of a 2-D Dense layer with seeded weights and data, and the parameters and
    losses of a small model after three training steps. Only the public interface is used, and nothing here depends on the 3-D
    feature, so the same function runs on the tree of commit 699b9b8. """
    from ztlearn import backend as B
    from ztlearn.dl.layers import Dense
    from ztlearn.dl.models import Sequential
    out = {}
    for backend_name, mode in (configs or CONFIGS):
        try:
            B.set_backend(backend_name)
        except ImportError:
            continue
        B.set_differentiation(mode)
        tag = '{}-{}'.format(backend_name, mode)
        for cid, dtype, n, din, units in DENSE_CASES:
            B.set_floatx(dtype)
            layer = Dense(units)
            layer.weight_initializer = 'he_uniform'
            layer.build((din,))
            rng = np.random.RandomState(100 + n + din + units)
            layer.weights.value[...] = B.asarray(rng.uniform(-0.5, 0.5, (din, units)), dtype = dtype)
            layer.bias.value[...]    = B.asarray(rng.uniform(-0.5, 0.5, (1, units)), dtype = dtype)
            x = rng.randn(n, din)
            r = rng.randn(n, units)
            y, dx, pg = pass_for(mode, layer, x, r, backend_name)
            out['{}/{}'.format(tag, cid)] = {'y': encode(y), 'dx': encode(dx), 'w': encode(pg['dense/weights']), 'b': encode(pg['dense/bias'])}
        for dtype in DTYPES:
            B.set_floatx(dtype)
            B.seed(3)
            model = Sequential(init_method = 'he_uniform')
            model.add(Dense(8, activation = 'relu', input_shape = (6,)))
            model.add(Dense(3, activation = 'softmax'))
            model.compile(loss = 'categorical_crossentropy', optimizer = optimizer(0.01))
            rng = np.random.RandomState(55)
            for p in model.parameters():
                p.value[...] = B.asarray(rng.uniform(-0.5, 0.5, tuple(p.value.shape)), dtype = dtype)
            xs = rng.randn(12, 6)
            ys = np.eye(3)[rng.randint(0, 3, 12)]
            losses = []
            for i in range(3):
                loss, _ = model.train_on_batch(xs, ys, epoch_num = i + 1, batch_num = i, batch_size = 12)
                losses.append(float(loss))
            out['{}/train-{}'.format(tag, dtype)] = {'params': {p.name: encode(to_np(p.value)) for p in model.parameters()},
                                                    'loss': [float(v).hex() for v in losses]}
    B.set_backend('numpy')
    B.set_floatx('float32')
    B.set_differentiation('manual')
    return out
