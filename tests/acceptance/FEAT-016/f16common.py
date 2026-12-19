# -*- coding: utf-8 -*-
"""Shared helpers of the FEAT-016 acceptance tests. Only the public interface of the library is used. Expected values come from the spec (sections 4 and 5):
an independent numpy formulation of self-attention, cross-attention (with the optional key mask and the causal mask, rotary), of the masked loss, and of the
shorter-model equivalence; finite differences in float64; stored values from 6b19be5 (gen_stored.py). Nothing here imports ztlearn at module level, so that
gen_stored.py can import it under the library of 6b19be5. The weights of every layer and model are set from a numpy generator keyed by the parameter name, so
they are the same on both backends and at both commits. The sizes of the tests are the named constants below."""

import math
import os
import re
import subprocess
import sys
import zlib

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))

COMMIT = '6b19be5'
PAD    = 0
START  = 1
EXAMPLE_DIR = os.path.join(ROOT, 'examples', 'text', 'seq2seq')
EXAMPLE     = os.path.join(EXAMPLE_DIR, 'seq2seq_transformer.py')

# a model with a pad token: sv, tv vocabularies, s, t lengths, d embedding, positions sinusoidal (no parameter, so a shorter source needs no other weights)
MODEL = dict(source_vocab = 6, target_vocab = 7, source_length = 5, target_length = 4, embedding_dim = 8, num_layers = 2, num_heads = 2, positional = 'sinusoidal')
SOURCES = [[3, 1, 4, 0, 0], [2, 5, 1, 3, 4], [5, 2, 0, 0, 0]]            # right-padded with PAD = 0; real tokens are 1..5
TARGETS = [[2, 3, 0, 0], [4, 5, 6, 2], [6, 0, 0, 0]]                     # right-padded targets
REAL_SRC = [3, 5, 2]
REAL_TGT = [2, 4, 1]


# ------------------------------------------------------------------ configuration and conversion

def need(name):
    if name == 'torch':
        pytest.importorskip('torch')


def setup(backend = 'numpy', mode = 'manual', floatx = 'float64', seed = 11):
    from ztlearn import backend as B
    need(backend)
    B.set_backend(backend)
    B.set_floatx(floatx)
    B.set_differentiation(mode)
    B.seed(seed)
    return B


def to_np(x):
    if hasattr(x, 'detach') and hasattr(x, 'cpu'):
        return np.array(x.detach().cpu().numpy(), copy = True)
    return np.array(x, copy = True)


def arr(a, dtype = None):
    from ztlearn import backend as B
    return B.asarray(np.asarray(a), dtype = dtype or B.floatx())


def ints(a):
    from ztlearn import backend as B
    return B.asarray(np.asarray(a), dtype = 'int64')


def seed_random(model, seed = 7, scale = 0.6):
    from ztlearn import backend as B
    for p in model.parameters():
        rng = np.random.RandomState((seed * 7919 + zlib.crc32(p.name.encode())) % (2 ** 32))
        a   = rng.uniform(-scale, scale, tuple(p.value.shape))
        if p.name.endswith('gamma'):
            a = a + 1.0
        p.value[...] = B.asarray(a, dtype = B.dtype(p.value))


def param_dict(layer):
    return {p.name: to_np(p.value) for p in layer.parameters()}


def assert_close(got, ref, atol, label = ''):
    g, r = to_np(got).astype(np.float64), np.asarray(ref, dtype = np.float64)
    assert g.shape == r.shape, '{} shape {} != {}'.format(label, g.shape, r.shape)
    assert np.all(np.isfinite(g)), label + ' has non-finite values'
    assert np.allclose(g, r, rtol = 0.0, atol = atol), '{} max abs diff {:.3g}'.format(label, float(np.max(np.abs(g - r))) if g.size else 0.0)


def assert_rel(got, ref, tol, label = ''):
    g, r  = to_np(got).astype(np.float64), np.asarray(ref, dtype = np.float64)
    scale = max(1.0, float(np.max(np.abs(r)))) if r.size else 1.0
    assert g.shape == r.shape, '{} shape {} != {}'.format(label, g.shape, r.shape)
    err = float(np.max(np.abs(g - r))) if g.size else 0.0
    assert err <= tol * scale, '{} max abs diff {:.3g}'.format(label, err)


def run(cmd, timeout = 6000, extra_env = None, cwd = None):
    env = {k: v for k, v in os.environ.items() if k not in ('ZTLEARN_BACKEND', 'ZTLEARN_DIFF', 'PYTHONHASHSEED')}
    env['PYTHONPATH'] = os.pathsep.join([ROOT, env.get('PYTHONPATH', '')])
    env['MPLBACKEND'] = 'Agg'
    env.update(extra_env or {})
    return subprocess.run(cmd, capture_output = True, text = True, env = env, cwd = cwd or ROOT, timeout = timeout)


def pytest_cmd(targets, extra = ()):
    return [sys.executable, '-m', 'pytest'] + list(targets) + ['-q', '-p', 'no:cacheprovider'] + list(extra)


def read(path):
    with open(os.path.join(ROOT, path) if not os.path.isabs(path) else path, encoding = 'utf-8') as f:
        return f.read()


def whole_word(name):
    return re.compile(r'(?<![A-Za-z0-9_])' + re.escape(name) + r'(?![A-Za-z0-9_])')


def stored(name):
    import json
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)


# ------------------------------------------------------------------ independent numpy formulation of attention (spec section 4 and 5)

def softmax_rows(scores, allowed):
    """ softmax over the last axis over the allowed entries; the others get weight exactly 0 """
    s = np.where(allowed, scores, -np.inf)
    s = s - np.max(s, axis = -1, keepdims = True)
    e = np.where(allowed, np.exp(s), 0.0)
    return e / np.sum(e, axis = -1, keepdims = True)


def rotate(x, rate_base = 10000.0):
    """ rotary position embedding of x (N, h, T, d): the feature pairs (2i, 2i + 1) of position t are turned by the angle t * base^(-2i / d) """
    n, h, t, d = x.shape
    out = x.copy()
    for pos in range(t):
        for i in range(d // 2):
            angle = pos * rate_base ** (-2.0 * i / d)
            c, s  = math.cos(angle), math.sin(angle)
            a, b  = x[..., pos, 2 * i], x[..., pos, 2 * i + 1]
            out[..., pos, 2 * i]     = a * c - b * s
            out[..., pos, 2 * i + 1] = a * s + b * c
    return out


def dense_np(params, name, x):
    return x @ params[name + '/weights'] + params[name + '/bias']


def heads_np(x, h):
    n, t, d = x.shape
    return x.reshape(n, t, h, d // h).transpose(0, 2, 1, 3)


def attention_np(params, prefix, query_in, context_in, heads, key_mask = None, causal = False, rotary = False):
    """ (output (N, T, D), weights (N, h, T, S)) of multi-head attention with the sublayers prefix/query, key, value, output; key_mask (N, S) non-zero = real """
    q = heads_np(dense_np(params, prefix + '/query', query_in), heads)
    k = heads_np(dense_np(params, prefix + '/key', context_in), heads)
    v = heads_np(dense_np(params, prefix + '/value', context_in), heads)
    if rotary:
        q, k = rotate(q), rotate(k)
    t, s    = q.shape[2], k.shape[2]
    allowed = np.ones((q.shape[0], 1, t, s), dtype = bool)
    if causal:
        allowed = allowed & np.tril(np.ones((t, s), dtype = bool))[None, None]
    if key_mask is not None:
        allowed = allowed & (np.asarray(key_mask) != 0)[:, None, None, :]
    w   = softmax_rows(q @ k.transpose(0, 1, 3, 2) / math.sqrt(q.shape[-1]), allowed)
    out = (w @ v).transpose(0, 2, 1, 3).reshape(query_in.shape[0], t, -1)
    return dense_np(params, prefix + '/output', out), w


def mask_for(lengths, size):
    """ (N, size) mask of ones for the first `lengths[n]` positions and zeros after """
    return (np.arange(size)[None, :] < np.asarray(lengths)[:, None]).astype(np.int64)


# ------------------------------------------------------------------ the masked loss (spec section 4)

def masked_loss_np(logits, labels):
    """ (loss, derivative, accuracy) of masked_scce: -1/N sum over the labels >= 0 of log p[y]; (softmax - onehot) / N there, 0 elsewhere; accuracy over them """
    logits = np.asarray(logits, dtype = np.float64)
    labels = np.asarray(labels)
    n      = logits.shape[0]
    z      = logits - logits.max(axis = -1, keepdims = True)
    logp   = z - np.log(np.exp(z).sum(axis = -1, keepdims = True))
    real   = labels >= 0
    safe   = np.where(real, labels, 0)
    picked = np.take_along_axis(logp, safe[..., None], axis = -1)[..., 0]
    loss   = -np.sum(np.where(real, picked, 0.0)) / n
    soft   = np.exp(logp)
    onehot = (safe[..., None] == np.arange(logits.shape[-1])).astype(np.float64)
    grad   = np.where(real[..., None], soft - onehot, 0.0) / n
    acc    = float(np.mean((logits.argmax(axis = -1) == labels)[real])) if real.any() else 0.0
    return float(loss), grad, acc


# ------------------------------------------------------------------ models and layers

def model_kwargs(**overrides):
    kw = dict(MODEL)
    kw.update(overrides)
    return kw


def make_model(seed = 7, compile_it = True, **overrides):
    from ztlearn.dl.models import Transformer
    from ztlearn.optimizers import register_opt
    model = Transformer(**model_kwargs(**overrides))
    seed_random(model, seed)
    if compile_it:
        model.compile(optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
    return model


def joined(sources, targets, start = START, pad = PAD):
    """ (inputs (N, S + T), labels (N, T)) with -1 at pad positions, written here (teacher forcing) """
    src, tgt = np.asarray(sources, dtype = np.int64), np.asarray(targets, dtype = np.int64)
    inputs   = np.concatenate([src, np.full((len(tgt), 1), start, dtype = np.int64), tgt[:, :-1]], axis = 1)
    labels   = np.where(tgt == pad, -1, tgt).astype(np.int64)
    return inputs, labels


def int_grads(model, x, y):
    """ (loss, {name: gradient}) of the engine of the active mode for one batch, as Trainer passes it """
    from ztlearn import backend as B
    from ztlearn.differentiation import get_engine
    engine  = get_engine()
    data    = B.asarray(np.array(x), dtype = B.floatx())
    label   = B.asarray(np.array(y), dtype = model.objective.label_dtype or B.floatx())
    loss, _ = engine.gradients(model, model.objective, data, label)
    grads   = {p.name: to_np(p.grad) for p in model.parameters() if p.trainable and p.grad is not None}
    for p in model.parameters():
        p.grad = None
    engine.release(model)
    return float(loss), grads


def fd_entries(scalar_fn, p, indices, h = 1e-6):
    from ztlearn import backend as B
    original = to_np(p.value)
    out = []
    for i in indices:
        vals = {}
        for sign in (1.0, -1.0):
            moved = original.copy().reshape(-1)
            moved[i] += sign * h
            p.value[...] = B.asarray(moved.reshape(original.shape), dtype = B.dtype(p.value))
            vals[sign] = scalar_fn()
        out.append((vals[1.0] - vals[-1.0]) / (2 * h))
    p.value[...] = B.asarray(original, dtype = B.dtype(p.value))
    return np.array(out)


def sample_indices(size, name, limit = 30, count = 6):
    if size <= limit:
        return list(range(size))
    rng = np.random.RandomState(zlib.crc32(name.encode()) % (2 ** 32))
    return sorted(set([0, size - 1] + rng.choice(size, count, replace = False).tolist()))


def make_layer(kind, mask_kwargs = None, seed = 7, **kw):
    """ a built, seeded layer named 'lyr' of kind 'mha', 'block', 'cross' or 'decoder' on N = 3 inputs of lengths T = 5 (S = 6, C = 6 for the two-input kinds) """
    from ztlearn.dl.layers import MultiHeadAttention, TransformerBlock, CrossAttention, DecoderBlock
    T, S, D, C = 5, 6, 8, 6
    if kind == 'mha':
        layer, shape = MultiHeadAttention(2, **kw), (T, D)
    elif kind == 'block':
        layer, shape = TransformerBlock(2, **kw), (T, D)
    elif kind == 'cross':
        layer, shape = CrossAttention(2), [(T, D), (S, C)]
    else:
        layer, shape = DecoderBlock(2, **kw), [(T, D), (S, C)]
    layer.name = 'lyr'
    layer.build(shape)
    seed_random(layer, seed)
    return layer


def layer_inputs(kind, seed = 3):
    rng = np.random.RandomState(seed)
    x   = rng.normal(0, 1, (3, 5, 8))
    return x if kind in ('mha', 'block') else [x, rng.normal(0, 1, (3, 6, 6))]


# ------------------------------------------------------------------ the unmasked path (AC-02): scenarios whose results are stored from 6b19be5

def unmasked_scenario(backend = 'numpy'):
    """ outputs and gradients of the four layers, of a Transformer without pad_token (logits, loss, gradients) and its translate tokens, all called as at 6b19be5
    (no mask, no pad token, no end token); float64, manual; returns a JSON-able dict """
    from ztlearn import backend as B
    from ztlearn.dl.models import Transformer
    from ztlearn.optimizers import register_opt
    out = {}
    for name, kind, kw in (('mha_causal', 'mha', dict(causal = True)), ('mha_rotary', 'mha', dict(rotary = True)), ('block', 'block', dict(causal = True)),
                           ('cross', 'cross', {}), ('decoder', 'decoder', {})):
        setup(backend, 'manual', 'float64')
        layer = make_layer(kind, **kw)
        x     = layer_inputs(kind)
        given = arr(x) if kind in ('mha', 'block') else [arr(x[0]), arr(x[1])]
        y     = layer.forward(given, True)
        g     = layer.backward(arr(np.random.RandomState(5).normal(0, 1, tuple(y.shape))))
        grads = {p.name: to_np(p.grad).tolist() for p in layer.parameters()}
        gs    = [to_np(v).tolist() for v in (g if isinstance(g, (list, tuple)) else [g])]
        out[name] = {'output': to_np(y).tolist(), 'input_gradients': gs, 'grads': grads, 'weights': to_np(layer.attention_weights).tolist()}
    setup(backend, 'manual', 'float64')
    sizes = dict(source_vocab = 6, target_vocab = 7, source_length = 4, target_length = 3, embedding_dim = 8, num_layers = 2, num_heads = 2)
    for pos in ('learned', 'sinusoidal'):
        model = Transformer(positional = pos, **sizes)
        seed_random(model)
        model.compile(optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
        rng = np.random.RandomState(2)
        x   = np.concatenate([rng.randint(0, 6, (3, 4)), rng.randint(0, 7, (3, 3))], axis = 1)
        y   = rng.randint(0, 7, (3, 3))
        logits = to_np(model.forward(arr(x), False)).tolist()
        loss, grads = int_grads(model, x, y)
        B.seed(4)
        sampled = model.translate(x[:, :4], 2, temperature = 1.0, top_k = 3).tolist()
        out['model_' + pos] = {'logits': logits, 'loss': loss, 'grads': {k: v.tolist() for k, v in grads.items()}, 'greedy': model.translate(x[:, :4], 2).tolist(),
                               'sampled': sampled, 'draw': to_np(B.uniform(0.0, 1.0, (4,), dtype = 'float64')).tolist()}
    return out
