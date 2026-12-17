# -*- coding: utf-8 -*-
"""Shared helpers of the FEAT-012 acceptance tests. Only the public interface of the library and of the example is used. Expected values
come from the spec (section 4): the rotation and the rotated attention are written here with numpy from the formulas of the spec
(pairs (2i, 2i + 1), angle t * 10000 ^ (-2i / d), applied to the query and the key of each head after the split, the value not rotated),
never taken from an implementation; the layers of spec section 4 assembled by hand in a plain Sequential; stored values taken from commit
ae180a0 (gen_stored.py); plain-Python references. numpy is used here to build inputs and to compare (allowed in tests); torch is imported
lazily. Nothing in this file imports ztlearn at module level, so gen_stored.py can import it under the library of ae180a0.
The settings of the AC-08 task are the named constants below."""

import math
import os
import re
import subprocess
import sys
import time
import zlib

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))

COMMIT     = 'ae180a0'
BACKENDS   = ['numpy', 'torch']
CONFIGS    = [('numpy', 'manual'), ('numpy', 'auto'), ('torch', 'manual'), ('torch', 'auto')]
CONFIG_IDS = ['-'.join(c) for c in CONFIGS]
NORMALIZATIONS = ['layer', 'rms']
FEAT007_ARGS   = ['vocab_size', 'max_length', 'embedding_dim', 'num_layers', 'num_heads', 'units', 'activation', 'dropout',
                  'normalization', 'positional', 'init_method', 'model_name', 'layer_prefix']
GPT_ARGS_16    = FEAT007_ARGS + ['num_experts', 'expert_top_k', 'tie_weights']
BLOCK_ARGS     = ['num_heads', 'units', 'activation', 'dropout', 'causal', 'normalization', 'feed_forward']
MHA_ARGS       = ['num_heads', 'causal']

BASE = 10000.0

# ------------------------------------------------------------------ sizes
SPEC = dict(vocab_size = 10, max_length = 8, embedding_dim = 16, num_layers = 2, num_heads = 4)       # the models of spec section 5
EQ   = dict(vocab_size = 7, max_length = 5, embedding_dim = 8, num_layers = 2, num_heads = 2, units = 8)   # numerical tests
FD_STEP = 1e-6

# ------------------------------------------------------------------ AC-08: the task
# "the previous token": y[0] = x[0] and y[t] = x[t - 1] for t >= 1, on random token rows. Without position information the output of a
# causal block at t depends on x[t] and on the bag of the earlier tokens only (a permutation of x[0..t-1] cannot change it), so the previous
# token cannot be found; the rotated attention can find it by the relative offset 1. Model: GPT(VOCAB, SEQ, EMB, BLOCKS, HEADS, units = HIDDEN,
# positional = 'rotary'), loss 'sparse_categorical_crossentropy', adam, float64, weights from seed_task.
VOCAB, SEQ, EMB, HEADS, BLOCKS = 6, 8, 16, 2, 1
HIDDEN                         = 32
TRAIN_N, EVAL_N                = 256, 256
TRAIN_SEED, EVAL_SEED          = 61, 62
EPOCHS, BATCH, LR              = 60, 32, 0.01
MODEL_SEED                     = 41
SHUFFLE_SEED                   = 5
EMBEDDING_SCALE                = 0.5
LOSS_FACTOR                    = 0.2    # mean loss of the last epoch is at most this times the mean loss of the first epoch
ACCURACY_MIN                   = 0.9    # held-out next-token accuracy (of the previous-token rule) and share of right greedy tokens
CONTROL_ACCURACY_MAX           = 0.75   # the same model without any positional information stays below this (a bag-of-tokens model cannot name the previous token for t >= 2; positions 0 and 1 are solvable, so the ceiling is near 0.56)
PROMPT_LEN, NEW_TOKENS         = 3, 10  # greedy continuation of held-out prompts (more new tokens than SEQ: the window slides)

# ------------------------------------------------------------------ the example
EXAMPLE_DIR = os.path.join(ROOT, 'examples', 'text', 'shakespeare')
EXAMPLE     = os.path.join(EXAMPLE_DIR, 'shakespeare_gpt.py')
TEXT_DIR    = os.path.join(ROOT, 'ztlearn', 'datasets', 'text')
SHORT_TEXT  = 'tinyshakespeare_short.txt'
BIG_TEXT    = 'tinyshakespeare.txt'
DEFAULTS = dict(text = BIG_TEXT, chars = 200000, length = 64, step = 8, embedding = 64, layers = 2, heads = 4, dropout = 0.0, epochs = 5,
                batch_size = 32, lr = 0.003, validation = 0.1, prompt = 'ROMEO:', generate = 300, temperature = 0.8, top_k = 20, seed = 1)
SMALL = dict(text = SHORT_TEXT, chars = 3000, length = 16, step = 8, embedding = 16, layers = 1, heads = 2, epochs = 2,
             batch_size = 16, generate = 50, prompt = 'First', seed = 1)
MOE_OPTS   = dict(experts = 3, expert_top_k = 2)
THREAD_ENV = {'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4'}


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


def arr(a):
    """ a numpy array as an array of the active backend, in the active floatx """
    from ztlearn import backend as B
    return B.asarray(np.asarray(a), dtype = B.floatx())


def assert_close(got, ref, atol, label = ''):
    g, r = to_np(got), np.asarray(ref)
    assert g.shape == r.shape, '{} shape {} != {}'.format(label, g.shape, r.shape)
    assert np.all(np.isfinite(g)), '{} has non-finite values'.format(label)
    assert np.allclose(g.astype(np.float64), r.astype(np.float64), rtol = 0.0, atol = atol), \
        '{} max abs diff {:.3g}'.format(label, float(np.max(np.abs(g.astype(np.float64) - r.astype(np.float64)))) if g.size else 0.0)


def fd_grad(scalar_fn, x, h = FD_STEP):
    """ central differences of scalar_fn at x (every entry) """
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


def relative_error(got, ref):
    """ max |got - ref| over the largest |ref| of the array (a relative error that does not blow up on entries near zero) """
    got, ref = np.asarray(got, dtype = np.float64), np.asarray(ref, dtype = np.float64)
    return float(np.max(np.abs(got - ref)) / max(float(np.max(np.abs(ref))), 1e-12))


# ------------------------------------------------------------------ the rotation, from spec section 4 (numpy, float64)

def angles(length, size, offset = 0):
    """ angle[t, i] = (t + offset) * 10000 ^ (-2 i / size) for t = 0 .. length - 1, i = 0 .. size / 2 - 1 """
    assert size % 2 == 0
    return np.array([[(t + offset) * BASE ** (-2.0 * i / size) for i in range(size // 2)] for t in range(length)], dtype = np.float64)


def rotate_ref(x, offset = 0):
    """ x of shape (..., T, d): pair i = (x[..., t, 2i], x[..., t, 2i + 1]) is rotated by the angle (t + offset) * w_i:
    x'[2i] = x[2i] cos - x[2i + 1] sin,  x'[2i + 1] = x[2i] sin + x[2i + 1] cos """
    x   = np.asarray(x, dtype = np.float64)
    ang = angles(x.shape[-2], x.shape[-1], offset)
    c, s = np.cos(ang), np.sin(ang)
    out = np.empty_like(x)
    out[..., 0::2] = x[..., 0::2] * c - x[..., 1::2] * s
    out[..., 1::2] = x[..., 0::2] * s + x[..., 1::2] * c
    return out


def rotate_back_ref(g, offset = 0):
    """ the gradient rule of spec section 4: dx[2i] = dx'[2i] cos + dx'[2i + 1] sin,  dx[2i + 1] = -dx'[2i] sin + dx'[2i + 1] cos """
    g   = np.asarray(g, dtype = np.float64)
    ang = angles(g.shape[-2], g.shape[-1], offset)
    c, s = np.cos(ang), np.sin(ang)
    out = np.empty_like(g)
    out[..., 0::2] = g[..., 0::2] * c + g[..., 1::2] * s
    out[..., 1::2] = -g[..., 0::2] * s + g[..., 1::2] * c
    return out


def short(p):
    """ 'query/weights' from 'att/query/weights', 'attention/query/weights' from 'blk/attention/query/weights': the name without the layer's """
    return p.name.split('/', 1)[1]


def softmax_rows(scores, mask):
    s = np.where(mask, scores, -np.inf)
    s = s - np.max(s, axis = -1, keepdims = True)
    e = np.where(mask, np.exp(s), 0.0)
    return e / np.sum(e, axis = -1, keepdims = True)


def attention_ref(x, p, heads, causal, rotary, offset = 0, rotate_keys = True):
    """ MultiHeadAttention of the spec for the parameters p ({'query/weights': ..., 'query/bias': ..., ... 'output/bias'}), float64.
    Returns (output (N, T, D), weights (N, h, T, T), scores (N, h, T, T)). The rotation (rotary = True) is applied to the query and the key of
    each head after the split and before the scores; the value is not rotated; offset shifts every position (the test's own construction for
    property P); rotate_keys = False is the control of a wrong scheme (the query only). """
    x = np.asarray(x, dtype = np.float64)
    n, t, dim = x.shape
    size = dim // heads

    def proj(name):
        return x @ p[name + '/weights'] + p[name + '/bias']

    def split(a):
        return a.reshape(n, t, heads, size).transpose(0, 2, 1, 3)

    q, k, v = split(proj('query')), split(proj('key')), split(proj('value'))
    if rotary:
        q = rotate_ref(q, offset)
        if rotate_keys:
            k = rotate_ref(k, offset)
    scores = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(size)
    mask   = np.tril(np.ones((t, t), dtype = bool)) if causal else np.ones((t, t), dtype = bool)
    weights = softmax_rows(scores, mask)
    joined  = (weights @ v).transpose(0, 2, 1, 3).reshape(n, t, dim)
    return joined @ p['output/weights'] + p['output/bias'], weights, scores


def param_arrays(layer):
    """ the parameters of the layer keyed relative to the layer's own name ('query/weights' for att/query/weights, also when the layer is
    itself a sublayer: 'blk/attention/query/weights' gives 'query/weights') """
    prefix = layer.name + '/'
    return {p.name[len(prefix):]: to_np(p.value).astype(np.float64) for p in layer.parameters()}


# ------------------------------------------------------------------ weights from formulas

def formula_values(name, shape):
    """ 0.5 * sin(0.37 * k + phase(name)) for the flat index k = 1, 2, ...; gains (names ending in gamma) are 1 + 0.4 * that. Closed
    formula keyed on the parameter name: the initializers' draws are not used """
    size  = int(np.prod(shape))
    k     = np.arange(size, dtype = np.float64) + 1.0
    phase = (zlib.crc32(name.encode()) % 1000) / 100.0
    a     = 0.5 * np.sin(0.37 * k + phase)
    if name.endswith('gamma'):
        a = 1.0 + 0.4 * a
    return a.reshape(tuple(shape))


def formula_input(shape, phase = 0.0, scale = 1.0):
    """ a closed formula for an input array: scale * sin(0.53 k + phase) + 0.2 cos(1.3 k) over the flat index k """
    size = int(np.prod(shape))
    k    = np.arange(size, dtype = np.float64) + 1.0
    return (scale * np.sin(0.53 * k + phase) + 0.2 * np.cos(1.3 * k)).reshape(tuple(shape))


def set_formula(model):
    from ztlearn import backend as B
    for p in model.parameters():
        p.value[...] = B.asarray(formula_values(p.name, tuple(p.value.shape)), dtype = B.dtype(p.value))


def seed_random(model, seed = 7, scale = 0.5):
    """ every parameter gets seeded numpy values keyed by its name (gains are 1 + uniform): same names, same values on any backend """
    from ztlearn import backend as B
    for p in model.parameters():
        rng = np.random.RandomState((seed * 7919 + zlib.crc32(p.name.encode())) % (2 ** 32))
        a   = rng.uniform(-scale, scale, tuple(p.value.shape))
        if p.name.endswith('gamma'):
            a = a + 1.0
        p.value[...] = B.asarray(a, dtype = B.dtype(p.value))


def seed_task(model, seed = MODEL_SEED):
    """ training-friendly values keyed by name: gains ones, shifts and biases zeros, the token table normal with standard deviation
    EMBEDDING_SCALE, the position table standard normal, other weights Glorot uniform """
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
                a = EMBEDDING_SCALE * rng.randn(*shape)
            elif p.name.startswith('positionalembedding'):
                a = rng.randn(*shape)
            else:
                limit = math.sqrt(6.0 / (shape[0] + shape[1]))
                a = rng.uniform(-limit, limit, shape)
        p.value[...] = B.asarray(a, dtype = B.dtype(p.value))


def param_values(model):
    return {p.name: to_np(p.value) for p in model.parameters()}


def same_values(a, b):
    return sorted(a) == sorted(b) and all(np.array_equal(a[n], b[n]) for n in a)


def optimizer(lr = 0.01, name = 'adam'):
    from ztlearn.optimizers import register_opt
    return register_opt(optimizer_name = name, lr = lr)


def tokens_np(n, t, vocab, seed = 3):
    return np.random.RandomState(seed).randint(0, vocab, (n, t)).astype(np.int64)


def parameter_count(model):
    from ztlearn import backend as B
    return sum(int(B.size(p.value)) for p in model.parameters())


# ------------------------------------------------------------------ layers

def layers_module():
    from ztlearn.dl import layers
    return layers


def make_mha(heads = 2, dim = 8, built_len = 6, causal = False, rotary = None, name = 'att', seed = None, scale = 0.5):
    """ a built MultiHeadAttention named `name`; `rotary` None leaves the argument out (the call of ae180a0); weights from the closed formula
    (seed None) or seeded numpy values keyed by name """
    from ztlearn.dl.layers import MultiHeadAttention
    kwargs = dict(causal = causal)
    if rotary is not None:
        kwargs['rotary'] = rotary
    layer = MultiHeadAttention(heads, **kwargs)
    layer.name = name
    layer.build((built_len, dim))
    if seed is None:
        set_formula(layer)
    else:
        seed_random(layer, seed, scale)
    return layer


def make_block(heads = 2, dim = 8, built_len = 6, causal = False, rotary = None, normalization = 'layer', units = 8, dropout = 0.0,
               feed_forward = None, name = 'blk', seed = None, scale = 0.5):
    from ztlearn.dl.layers import TransformerBlock
    kwargs = dict(causal = causal, normalization = normalization, dropout = dropout)
    if units is not None and feed_forward is None:
        kwargs['units'] = units
    if feed_forward is not None:
        kwargs['feed_forward'] = feed_forward
    if rotary is not None:
        kwargs['rotary'] = rotary
    layer = TransformerBlock(heads, **kwargs)
    layer.name = name
    layer.build((built_len, dim))
    if seed is None:
        set_formula(layer)
    else:
        seed_random(layer, seed, scale)
    return layer


def sublayer(layer, short_name):
    found = [s for s in layer.sublayers() if s.name == '{}/{}'.format(layer.name, short_name)]
    assert len(found) == 1, (short_name, [s.name for s in layer.sublayers()])
    return found[0]


def attention_of(block):
    return sublayer(block, 'attention')


def gpt_class():
    from ztlearn.dl.models import GPT
    return GPT


def make_gpt(base = None, **kwargs):
    """ GPT with the sizes of `base` (default SPEC), overridden by kwargs """
    sizes = dict(base if base is not None else SPEC)
    sizes.update(kwargs)
    return gpt_class()(**sizes)


def by_hand(vocab_size, max_length, embedding_dim, num_layers, num_heads, units = None, activation = 'gelu', dropout = 0.0,
            normalization = 'layer', positional = 'rotary', init_method = 'glorot_uniform', layer_prefix = '', num_experts = None,
            expert_top_k = None, tie = False):
    """ the layers of spec section 4 added by hand to a plain Sequential, in the order of the GPT table: for positional = 'rotary' no
    positional layer and every block with rotary = True; 'learned' and 'sinusoidal' the positional layer and blocks without rotary; 'none'
    (the control of AC-08) neither the positional layer nor the rotation """
    from ztlearn.dl.layers import Embedding, PositionalEmbedding, PositionalEncoding, Dropout, TransformerBlock, MixtureOfExperts
    from ztlearn.dl.layers import LayerNormalization, RMSNorm, Dense, TiedDense
    from ztlearn.dl.models import Sequential
    model = Sequential(init_method = init_method, layer_prefix = layer_prefix)
    embedding = Embedding(vocab_size, embedding_dim, input_length = max_length)
    model.add(embedding)
    if positional == 'learned':
        model.add(PositionalEmbedding(max_length))
    elif positional == 'sinusoidal':
        model.add(PositionalEncoding())
    if dropout > 0:
        model.add(Dropout(dropout))
    extra = dict(rotary = True) if positional == 'rotary' else {}
    for _ in range(num_layers):
        if num_experts is None:
            model.add(TransformerBlock(num_heads, units, activation, dropout, causal = True, normalization = normalization, **extra))
        else:
            experts = MixtureOfExperts(num_experts, top_k = expert_top_k, units = units, activation = activation)
            model.add(TransformerBlock(num_heads, dropout = dropout, causal = True, normalization = normalization, feed_forward = experts, **extra))
    model.add(LayerNormalization() if normalization == 'layer' else RMSNorm())
    model.add(TiedDense(embedding) if tie else Dense(vocab_size))
    return model


# ------------------------------------------------------------------ expected names and sizes (spec section 4)

def expected_names(num_layers, num_experts = None, positional = 'rotary', normalization = 'layer', prefix = '', tie = False):
    """ the sorted parameter names of a GPT: only 'learned' has the positional weights; with tie there is no dense_1 """
    names = [prefix + 'embedding_1/weights']
    if positional == 'learned':
        names.append(prefix + 'positionalembedding_1/weights')
    norm = ['gamma', 'beta'] if normalization == 'layer' else ['gamma']
    for b in range(1, num_layers + 1):
        base = '{}transformerblock_{}/'.format(prefix, b)
        names += [base + 'norm_1/' + n for n in norm] + [base + 'norm_2/' + n for n in norm]
        names += [base + 'attention/{}/{}'.format(q, w) for q in ('query', 'key', 'value', 'output') for w in ('weights', 'bias')]
        if num_experts is None:
            names += [base + 'feed_forward/{}/{}'.format(l, w) for l in ('hidden', 'output') for w in ('weights', 'bias')]
        else:
            names += [base + 'feed_forward/gate/weights', base + 'feed_forward/gate/bias']
            for e in range(num_experts):
                names += [base + 'feed_forward/expert_{}/{}/{}'.format(e, l, w) for l in ('hidden', 'output') for w in ('weights', 'bias')]
    if normalization == 'layer':
        names += [prefix + 'layernormalization_1/gamma', prefix + 'layernormalization_1/beta']
    else:
        names.append(prefix + 'rmsnorm_1/gamma')
    if not tie:
        names += [prefix + 'dense_1/weights', prefix + 'dense_1/bias']
    return sorted(names)


def expected_count(vocab, length, dim, layers, heads, units, experts = None, positional = 'rotary', normalization = 'layer', tie = False):
    """ the number of scalar weights, from the sizes alone (experts None: plain feed-forward blocks); only 'learned' has length * dim
    position weights """
    hidden = units if units is not None else 4 * dim
    ff     = dim * hidden + hidden + hidden * dim + dim
    norm   = 2 * dim if normalization == 'layer' else dim
    attn   = 4 * (dim * dim + dim)
    gate   = 0 if experts is None else dim * experts + experts
    nets   = 1 if experts is None else experts
    block  = 2 * norm + attn + gate + nets * ff
    total  = vocab * dim + (length * dim if positional == 'learned' else 0) + layers * block + norm
    return total if tie else total + dim * vocab + vocab


# ------------------------------------------------------------------ passes of a layer in each mode

def manual_pass(layer, x, r):
    """ forward (training) and the hand-written backward with the incoming gradient r: (output, input gradient, {short name: parameter
    gradient}) as numpy """
    for p in layer.parameters():
        p.grad = None
    out = to_np(layer.forward(arr(x), True))
    dx  = to_np(layer.backward(arr(r)))
    return out, dx, {short(p): (None if p.grad is None else to_np(p.grad)) for p in layer.parameters()}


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


# ------------------------------------------------------------------ engines

def engine_grads(model, x, y, label_dtype = None):
    """ (loss, {parameter name: gradient as numpy}) of the engine of the active mode for one batch """
    from ztlearn import backend as B
    from ztlearn.differentiation import get_engine
    engine = get_engine()
    data   = B.asarray(np.array(x), dtype = B.floatx())
    label  = B.asarray(np.array(y), dtype = label_dtype or B.floatx())
    loss, _ = engine.gradients(model, model.objective, data, label)
    grads  = {p.name: to_np(p.grad) for p in model.parameters() if p.trainable and p.grad is not None}
    for p in model.parameters():
        p.grad = None
    engine.release(model)
    return float(loss), grads


def int_grads(model, x, y):
    return engine_grads(model, x, y, label_dtype = model.objective.label_dtype)


# ------------------------------------------------------------------ AC-08 data and training

def previous_token_data(n, seed, length = SEQ):
    """ random token rows x (n, length) over VOCAB and their targets: y[:, 0] = x[:, 0] and y[:, t] = x[:, t - 1] """
    x = np.random.RandomState(seed).randint(0, VOCAB, (n, length)).astype(np.int64)
    y = np.concatenate([x[:, :1], x[:, :-1]], axis = 1)
    return x, y


def task_model(lr = 0.01, seed = MODEL_SEED, **kwargs):
    args = dict(units = HIDDEN, positional = 'rotary')
    args.update(kwargs)
    model = gpt_class()(VOCAB, SEQ, EMB, BLOCKS, HEADS, **args)
    model.compile(optimizer = optimizer(lr))
    seed_task(model, seed)
    return model


def control_model(lr = 0.01, seed = MODEL_SEED):
    """ the same sizes and training, with neither a positional layer nor the rotation (assembled by hand) """
    from ztlearn import backend as B
    model = by_hand(VOCAB, SEQ, EMB, BLOCKS, HEADS, units = HIDDEN, positional = 'none')
    model.compile(loss = 'sparse_categorical_crossentropy', optimizer = optimizer(lr))
    seed_task(model, seed)
    return model


def train_task(model, epochs = EPOCHS):
    x, y   = previous_token_data(TRAIN_N, TRAIN_SEED)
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


def task_accuracy(model, x, y):
    pred = to_np(model.predict(x))
    assert pred.shape == x.shape + (VOCAB,), pred.shape
    return float(np.mean(np.argmax(pred, axis = -1) == y))


# ------------------------------------------------------------------ the example, run as a subprocess (the conventions of FEAT-008)

def merged(opts):
    out = dict(DEFAULTS)
    out.update(opts)
    return out


def to_args(opts):
    args = []
    for key, value in opts.items():
        args += ['--' + key.replace('_', '-'), str(value)]
    return args


class Result:
    def __init__(self, proc, elapsed):
        self.returncode = proc.returncode
        self.out        = proc.stdout.decode('utf-8', errors = 'replace')
        self.err        = proc.stderr.decode('utf-8', errors = 'replace')
        self.elapsed    = elapsed

    def tail(self):
        return 'exit {}\nSTDOUT:\n{}\nSTDERR:\n{}'.format(self.returncode, self.out[-2500:], self.err[-2500:])


def run_raw(args, backend = 'numpy', mode = 'manual', timeout = 900, cwd = None, script = None, pythonpath = None):
    env = {k: v for k, v in os.environ.items() if k not in ('ZTLEARN_BACKEND', 'ZTLEARN_DIFF', 'PYTHONHASHSEED')}
    env['PYTHONPATH'] = os.pathsep.join([pythonpath or ROOT, env.get('PYTHONPATH', '')])
    env['MPLBACKEND'] = 'Agg'
    env.update(THREAD_ENV)
    if backend != 'numpy':
        env['ZTLEARN_BACKEND'] = backend
    if mode != 'manual':
        env['ZTLEARN_DIFF'] = mode
    start = time.time()
    proc  = subprocess.run([sys.executable, script or EXAMPLE] + list(args), capture_output = True, env = env, cwd = cwd or EXAMPLE_DIR,
                           timeout = timeout)
    return Result(proc, time.time() - start)


_CACHE = {}


def run_example(opts, backend = 'numpy', mode = 'manual', extra = (), fresh = False):
    args = tuple(to_args(opts)) + tuple(extra)
    key  = (args, backend, mode)
    if fresh:
        return run_raw(args, backend, mode)
    if key not in _CACHE:
        _CACHE[key] = run_raw(args, backend, mode)
    return _CACHE[key]


RUN_RE   = re.compile(r'^shakespeare gpt: chars=(\d+) vocab=(\d+) train_windows=(\d+) valid_windows=(\d+) parameters=(\d+)$', re.M)
EPOCH_RE = re.compile(r'^epoch (\d+)/(\d+): train loss/token (\d+\.\d{4}) \| valid loss/token (\d+\.\d{4}) \| valid perplexity (\d+\.\d{2})$', re.M)
BLOCK_RE = re.compile(r'^--- generated ---\n(.*)\n--- end ---$', re.S | re.M)


def parse_run_line(out):
    found = RUN_RE.findall(out)
    assert len(found) == 1, 'expected exactly one run line, found {}'.format(len(found))
    return dict(zip(('chars', 'vocab', 'train_windows', 'valid_windows', 'parameters'), (int(v) for v in found[0])))


def parse_epoch_lines(out):
    return [(int(i), int(n), float(a), float(b), float(c)) for i, n, a, b, c in EPOCH_RE.findall(out)]


def epoch_line_strings(out):
    return [m.group(0) for m in EPOCH_RE.finditer(out)]


def run_line_string(out):
    m = RUN_RE.search(out)
    assert m is not None, out[-500:]
    return m.group(0)


def parse_block(out):
    assert out.count('--- generated ---') <= 1 and out.count('--- end ---') <= 1, 'more than one marker'
    m = BLOCK_RE.search(out)
    if m is None:
        assert '--- generated ---' not in out and '--- end ---' not in out, 'markers are not on lines of their own, in order'
    return None if m is None else m.group(1)


def read_text(name, chars):
    with open(os.path.join(TEXT_DIR, name), encoding = 'utf-8') as f:
        text = f.read()
    return text[:chars] if chars else text


def window_count(n_tokens, length, step):
    return 0 if n_tokens < length + 1 else (n_tokens - length - 1) // step + 1


def first_epoch_by_hand(opts, positional = None, experts = None, expert_top_k = None, backend_name = 'numpy', mode = 'manual'):
    """ the steps of the example (FEAT-008 section 4), done here with the public API on the given backend; returns (train loss/token,
    valid loss/token, parameter count, vocabulary size). With positional None the GPT call has no such argument (the model as at
    ae180a0); with experts None it has no expert arguments """
    from ztlearn import backend as B
    from ztlearn.dl.models import GPT
    from ztlearn.optimizers import register_opt
    from ztlearn.utils import CharTokenizer, next_token_pairs
    o      = merged(opts)
    text   = read_text(o['text'], o['chars'])
    tok    = CharTokenizer(text)
    tokens = tok.encode(text)
    n_valid = int(len(tokens) * o['validation'])
    train, valid = tokens[:len(tokens) - n_valid], tokens[len(tokens) - n_valid:]
    tx, ty = next_token_pairs(train, o['length'], o['step'])
    vx, vy = next_token_pairs(valid, o['length'], o['length'])
    need(backend_name)
    B.set_backend(backend_name)
    B.set_differentiation(mode)
    B.set_floatx('float32')
    B.seed(o['seed'])
    extra = {}
    if experts is not None:
        extra.update(num_experts = experts, expert_top_k = expert_top_k)
    if positional is not None:
        extra.update(positional = positional)
    model = GPT(tok.vocab_size, o['length'], o['embedding'], o['layers'], o['heads'], dropout = o['dropout'], **extra)
    model.compile(optimizer = register_opt(optimizer_name = 'adam', lr = o['lr']))
    stats = model.fit(tx, ty, batch_size = o['batch_size'], epochs = 1, validation_data = (vx, vy))
    return float(stats['train_loss'][0]) / o['length'], float(stats['valid_loss'][0]) / o['length'], parameter_count(model), tok.vocab_size


# ------------------------------------------------------------------ auto mode: no hand-written backward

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
