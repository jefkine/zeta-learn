# -*- coding: utf-8 -*-
"""Shared helpers of the FEAT-009 acceptance tests. Only the public interface of the library is used. numpy is used here to build inputs,
to compare and for finite differences (allowed in tests). The EXPECTED values come from the formulas of spec section 4 written out in plain
numpy (gate scores, kept set by a stable sort of the negated scores so that a tie keeps the lower index, softmax over the kept experts, the
experts written as output(activation(hidden(x))), weighted sum) from the weights read from the layer through parameters(); the activations
gelu (exact, x * Phi(x) with math.erf), relu and tanh are computed by this module with Python's math module, not by the library.
torch is imported lazily.

The settings of the AC-06 task are the named constants below, so that they can be tuned before the lock."""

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
CLASS      = 'MixtureOfExperts'

# ------------------------------------------------------------------ AC-06: the model and the task (tunable before the lock)
# task: output the input sequence reversed, y[t] = x[SEQ - 1 - t]; tokens uniform over VOCAB. Model: Embedding, PositionalEmbedding,
# one TransformerBlock(HEADS, feed_forward = MixtureOfExperts(EXPERTS, top_k = TOP_K, units = HIDDEN)), Dense(VOCAB), loss 'scce', adam,
# float64, weights seeded from numpy (seed_model), training batches in a fixed order.
VOCAB, SEQ, EMB, HEADS      = 5, 5, 16, 2
EXPERTS, TOP_K, HIDDEN      = 4, 2, 16
TRAIN_N                     = 256
TRAIN_SEED                  = 71
EPOCHS, BATCH, LR           = 10, 32, 0.01
MODEL_SEED, SHUFFLE_SEED    = 41, 5
LOSS_FACTOR                 = 0.1    # mean loss of the last epoch is at most LOSS_FACTOR times the mean loss of the first epoch
FROZEN_EPOCHS               = 3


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


def as_input(a):
    from ztlearn import backend as B
    return B.asarray(np.array(a, copy = True), dtype = B.floatx())


def is_plain(a):
    """ an array that is not traced: not a Variable of the tape, not a torch tensor with a graph """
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


# ------------------------------------------------------------------ plain references (section 4)

def act_ref(name, a):
    """ elementwise activation by Python's math module: exact gelu x * Phi(x), relu, tanh """
    f = {'gelu': lambda v: v * 0.5 * (1.0 + math.erf(v / math.sqrt(2.0))),
         'relu': lambda v: v if v > 0.0 else 0.0,
         'tanh': math.tanh}[name]
    a = np.asarray(a, dtype = np.float64)
    return np.array([f(v) for v in a.reshape(-1).tolist()], dtype = np.float64).reshape(a.shape)


ACTIVATIONS = ['gelu', 'relu', 'tanh']


def affine(x, w, b):
    """ x @ w + b over the last axis of x (float64) """
    return np.matmul(np.asarray(x, dtype = np.float64), np.asarray(w, dtype = np.float64)) + np.asarray(b, dtype = np.float64).reshape(-1)


def ff_ref(x, p, prefix = '', activation = 'gelu'):
    """ y = output(activation(hidden(x))); p holds '<prefix>hidden/weights' ... as float64 arrays """
    h = affine(x, p[prefix + 'hidden/weights'], p[prefix + 'hidden/bias'])
    return affine(act_ref(activation, h), p[prefix + 'output/weights'], p[prefix + 'output/bias'])


def kept_of(scores, top_k):
    """ boolean array like scores: True for the experts that are kept. top_k = None keeps every expert; otherwise the top_k experts with the
    largest score, the lower index first on a tie (a stable sort of the negated scores) """
    scores = np.asarray(scores, dtype = np.float64)
    if top_k is None:
        return np.ones(scores.shape, dtype = bool)
    order = np.argsort(-scores, axis = -1, kind = 'stable')[..., :top_k]
    keep  = np.zeros(scores.shape, dtype = bool)
    np.put_along_axis(keep, order, True, axis = -1)
    return keep


def gate_ref(scores, top_k):
    """ (w, keep): the softmax of the scores over the kept experts (the maximum of the kept ones taken out), 0 for the others """
    scores = np.asarray(scores, dtype = np.float64)
    keep   = kept_of(scores, top_k)
    top    = np.max(np.where(keep, scores, -np.inf), axis = -1, keepdims = True)
    e      = np.where(keep, np.exp(np.where(keep, scores, 0.0) - top), 0.0)
    return e / np.sum(e, axis = -1, keepdims = True), keep


def moe_ref(x, p, num_experts, top_k = None, activation = 'gelu'):
    """ (y, w, expert outputs list): y = sum_i w[..., i] * expert_i(x), w the gate weights of section 4; p holds 'gate/weights', 'gate/bias',
    'expert_<i>/hidden/weights' ... as float64 arrays """
    x      = np.asarray(x, dtype = np.float64)
    scores = affine(x, p['gate/weights'], p['gate/bias'])
    w, _   = gate_ref(scores, top_k)
    outs   = [ff_ref(x, p, 'expert_{}/'.format(i), activation) for i in range(num_experts)]
    y      = sum(w[..., i:i + 1] * outs[i] for i in range(num_experts))
    return y, w, outs


def score_gap(scores, top_k):
    """ the smallest gap, over the positions, between the top_k-th and the (top_k + 1)-th largest score (inf when every expert is kept) """
    s = np.sort(np.asarray(scores, dtype = np.float64), axis = -1)[..., ::-1]
    if top_k is None or top_k >= s.shape[-1]:
        return math.inf
    return float(np.min(s[..., top_k - 1] - s[..., top_k]))


# ------------------------------------------------------------------ layers

def short(layer, p):
    """ 'gate/weights' from 'lyr/gate/weights' """
    return p.name[len(layer.name) + 1:]


def moe_class():
    from ztlearn.dl import layers
    return getattr(layers, CLASS)


def seed_layer(layer, seed = 7, scale = 0.6):
    """ every parameter of the layer gets seeded numpy values keyed by its short name (uniform in [-scale, scale], gains 1 + uniform): the same on every backend """
    from ztlearn import backend as B
    for p in layer.parameters():
        name = short(layer, p)
        rng  = np.random.RandomState((seed * 7919 + zlib.crc32(name.encode())) % (2 ** 32))
        a    = rng.uniform(-scale, scale, tuple(p.value.shape))
        if name.endswith('gamma'):
            a = a + 1.0                                    # the gain of a normalisation layer is 1 + uniform
        p.value[...] = B.asarray(a, dtype = B.dtype(p.value))


def by_name(layer):
    return {short(layer, p): p for p in layer.parameters()}


def set_param(p, array):
    from ztlearn import backend as B
    p.value[...] = B.asarray(np.asarray(array, dtype = np.float64).reshape(tuple(p.value.shape)), dtype = B.dtype(p.value))


def build_moe(num_experts = 3, top_k = None, units = None, activation = 'gelu', shape = (3, 4), seed = 7, name = 'lyr', scale = 0.6):
    """ MixtureOfExperts built for the per-sample shape, named `name`, every parameter seeded """
    layer      = moe_class()(num_experts, top_k = top_k, units = units, activation = activation)
    layer.name = name
    layer.build(tuple(shape))
    seed_layer(layer, seed, scale)
    return layer


def param_arrays(layer):
    return {short(layer, p): to_np(p.value).astype(np.float64) for p in layer.parameters()}


def grad_arrays(layer):
    return {short(layer, p): (None if p.grad is None else to_np(p.grad)) for p in layer.parameters()}


def forward_np(layer, x, training = True):
    return to_np(layer.forward(as_input(x), training))


MIN_GAP = 0.05    # the gap between the k-th and the (k + 1)-th gate score at every position: far larger than any finite-difference step


def tie_free_gate(layer, x, ks, scale = 1.5, min_gap = MIN_GAP, vary = True):
    """ overwrite the gate weights and bias of the layer with the first seeded draw (uniform in [-scale, scale]) for which, on the rows of x, the
    gap between the k-th and (k + 1)-th largest gate score is at least `min_gap` at every position for every k of ks (None / E: nothing to check),
    and, with `vary`, the kept set is not the same at every position for each k with 1 <= k < E. Fails loudly when no draw does. Returns the
    gate scores (float64) of x """
    parts  = by_name(layer)
    w_shape, b_shape = tuple(parts['gate/weights'].value.shape), tuple(parts['gate/bias'].value.shape)
    rows   = np.asarray(x, dtype = np.float64)
    for s in range(1000):
        rng = np.random.RandomState(1000 + s)
        w, b = rng.uniform(-scale, scale, w_shape), rng.uniform(-scale, scale, b_shape)
        sc = affine(rows, w, b)
        if any(score_gap(sc, k) < min_gap for k in ks):
            continue
        if vary and any(k is not None and 1 <= k < sc.shape[-1] and len({tuple(r) for r in kept_of(sc, k).reshape(-1, sc.shape[-1]).tolist()}) < 2 for k in ks):
            continue
        set_param(parts['gate/weights'], w)
        set_param(parts['gate/bias'], b)
        return sc
    raise AssertionError('no gate draw gives a gap of {} between the kept and the other scores at every position: the test construction is wrong'.format(min_gap))


# ------------------------------------------------------------------ passes and gradient checks

def manual_pass(layer, x, r):
    """ forward (training) and hand-written backward: (output, input gradient, {short name: parameter gradient}) as numpy """
    for p in layer.parameters():
        p.grad = None
    out = to_np(layer.forward(as_input(x), True))
    dx  = to_np(layer.backward(as_input(r)))
    return out, dx, grad_arrays(layer)


def auto_pass(layer, x, r, backend_name):
    """ gradient of sum(forward(x) * r) with respect to the input and the parameters from the automatic engine of the backend (the numpy tape,
    torch.autograd): (output, input gradient, {short name: parameter gradient}) as numpy """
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


def fd_check(layer, x, r, dx, pg, rtol = 1e-5, atol = 1e-7):
    """ dx and every parameter gradient against central differences of sum(forward(x) * r) (float64): relative error below rtol """
    f = lambda v: float(np.sum(forward_np(layer, v) * r))
    assert_close(dx, fd_grad(f, x), atol, 'dx vs finite differences', rtol)
    for p in layer.parameters():
        original = to_np(p.value)

        def probe(v, p = p):
            p.value[...] = as_input(v)
            return f(x)

        num = fd_grad(probe, original)
        p.value[...] = as_input(original)
        assert_close(pg[short(layer, p)], num, atol, p.name + ' vs finite differences', rtol)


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


def engine_grads(model, x, y, objective = None):
    """ (loss, {parameter name: gradient as numpy}) of the engine of the active mode for one batch """
    from ztlearn import backend as B
    from ztlearn.differentiation import get_engine
    engine    = get_engine()
    objective = objective or model.objective
    data  = B.asarray(np.array(x), dtype = B.floatx())
    label = B.asarray(np.array(y), dtype = B.floatx())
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


def find_all(model, class_name):
    return [layer for layer in model.all_layers() if type(layer).__name__ == class_name]


def seed_model(model, seed = MODEL_SEED):
    """ every parameter from a seeded numpy generator keyed by its name: gains ones, shifts and biases zeros, the token and position tables
    standard normal, other weights Glorot uniform """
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
            elif len(shape) == 1:
                a = rng.uniform(-0.5, 0.5, shape)
            else:
                limit = math.sqrt(6.0 / (shape[0] + shape[1]))
                a = rng.uniform(-limit, limit, shape)
        p.value[...] = B.asarray(a, dtype = B.dtype(p.value))


def reverse_data(n, seed):
    """ (tokens int64 (n, SEQ), labels int64 (n, SEQ)): the label at position t is the token at position SEQ - 1 - t """
    x = np.random.RandomState(seed).randint(0, VOCAB, (n, SEQ)).astype(np.int64)
    return x, x[:, ::-1].copy()


def lm_model(lr = LR, seed = MODEL_SEED, top_k = TOP_K, blocks = 1, normalization = 'layer', dropout = 0.0, experts = EXPERTS):
    """ Embedding, PositionalEmbedding, `blocks` x TransformerBlock(HEADS, feed_forward = MixtureOfExperts(experts, top_k, HIDDEN)), Dense(VOCAB) """
    from ztlearn.dl.layers import Embedding, PositionalEmbedding, TransformerBlock, Dense
    from ztlearn.dl.models import Sequential
    model = Sequential(init_method = 'he_uniform')
    model.add(Embedding(VOCAB, EMB, input_length = SEQ))
    model.add(PositionalEmbedding())
    for _ in range(blocks):
        model.add(TransformerBlock(HEADS, dropout = dropout, normalization = normalization,
                                   feed_forward = moe_class()(experts, top_k = top_k, units = HIDDEN)))
    model.add(Dense(VOCAB))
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


# ------------------------------------------------------------------ AC-08 / AC-10: values that do not depend on the initializer
# Every parameter is set from a closed formula of its name and its flat index (a sine), so that a test can rebuild the same weights without
# depending on what the initializers draw. The formula, the inputs and the layer settings are used both by gen_stored.py (run on the tree of
# commit 5acfb2a) and by the tests.

def formula_values(name, shape):
    """ 0.5 * sin(0.37 * k + phase(name)) for the flat index k = 1, 2, ...; gains (names ending in gamma) are 1 + 0.4 * that """
    size  = int(np.prod(shape))
    k     = np.arange(size, dtype = np.float64) + 1.0
    phase = (zlib.crc32(name.encode()) % 1000) / 100.0
    a     = 0.5 * np.sin(0.37 * k + phase)
    if name.endswith('gamma'):
        a = 1.0 + 0.4 * a
    return a.reshape(tuple(shape))


def set_formula(layer_or_model):
    """ every parameter gets formula_values of its full name """
    from ztlearn import backend as B
    for p in layer_or_model.parameters():
        p.value[...] = B.asarray(formula_values(p.name, tuple(p.value.shape)), dtype = B.dtype(p.value))


def formula_input(shape, kind):
    """ 'x': 0.8 * cos(0.21 k + 0.5); 'r': 0.6 * sin(0.53 k + 1.1) """
    k = np.arange(int(np.prod(shape)), dtype = np.float64) + 1.0
    a = 0.8 * np.cos(0.21 * k + 0.5) if kind == 'x' else 0.6 * np.sin(0.53 * k + 1.1)
    return a.reshape(tuple(shape))


# TransformerBlock settings of AC-08, built as 'lyr' for the per-sample shape (3, 4) with a batch of 2
BLOCK_CASES = {'default'    : dict(args = (2,), kwargs = {}),
               'causal_rms' : dict(args = (2,), kwargs = dict(units = 6, activation = 'tanh', causal = True, normalization = 'rms'))}
BLOCK_SHAPE, BLOCK_BATCH = (3, 4), 2
SEEDED_INIT_SEED         = 123

# GPT of AC-10 (all weights from the formula; the file is stored in the suite)
GPT_KWARGS = dict(vocab_size = 11, max_length = 6, embedding_dim = 8, num_layers = 2, num_heads = 2, units = 12)


def gpt_tokens():
    return ((np.arange(12, dtype = np.int64) * 7 + 3) % GPT_KWARGS['vocab_size']).reshape(2, 6)


def block_case(name):
    """ the TransformerBlock of a BLOCK_CASES entry, named 'lyr', built for BLOCK_SHAPE, every parameter from the formula (floatx as set) """
    from ztlearn.dl.layers import TransformerBlock
    spec  = BLOCK_CASES[name]
    block = TransformerBlock(*spec['args'], **spec['kwargs'])
    block.name = 'lyr'
    block.build(BLOCK_SHAPE)
    set_formula(block)
    return block


def block_record(name):
    """ everything AC-08 stores for a block case, from the code that is imported (numpy, float64, manual): sublayers, parameters, output, gradients """
    from ztlearn import backend as B
    B.set_backend('numpy')
    B.set_floatx('float64')
    B.set_differentiation('manual')
    block = block_case(name)
    shape = (BLOCK_BATCH,) + BLOCK_SHAPE
    x, r  = formula_input(shape, 'x'), formula_input(shape, 'r')
    out, dx, grads = manual_pass(block, x, r)
    grads = {p.name: to_np(p.grad).tolist() for p in block.parameters()}
    return {'sublayers'  : [[s.name, type(s).__name__] for s in block.iter_layers()],
            'parameters' : [[p.name, list(p.value.shape)] for p in block.parameters()],
            'output'     : out.tolist(), 'dx': dx.tolist(), 'grads': grads}


def seeded_init_record():
    """ the values the initializers draw for TransformerBlock(2) added to a Sequential after B.seed(SEEDED_INIT_SEED) (numpy, float64): name -> values """
    from ztlearn import backend as B
    from ztlearn.dl.layers import TransformerBlock
    from ztlearn.dl.models import Sequential
    B.set_backend('numpy')
    B.set_floatx('float64')
    B.seed(SEEDED_INIT_SEED)
    model = Sequential(init_method = 'glorot_uniform')
    block = TransformerBlock(2)
    block.input_shape = BLOCK_SHAPE
    model.add(block)
    return {p.name: to_np(p.value).tolist() for p in model.parameters()}


def gpt_model():
    """ the GPT of GPT_KWARGS with every parameter from the formula (floatx as set) """
    from ztlearn.dl.models import GPT
    model = GPT(**GPT_KWARGS)
    set_formula(model)
    return model
