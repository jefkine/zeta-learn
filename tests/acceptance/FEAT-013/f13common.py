# -*- coding: utf-8 -*-
"""Shared helpers of the FEAT-013 acceptance tests. Only the public interface of the library is used. Expected values come from the spec:
the incremental mode of a layer must give the rows of a full pass of the same layer (FR-02), computed here by running the layer without
start_cache(); the learned positional rows are x + weights[L .. L + t - 1] (written here); stored values taken from commit 60c0b41
(gen_stored.py); plain-Python references. numpy is used here to build inputs and to compare (allowed in tests); torch is imported lazily.
Nothing in this file imports ztlearn at module level, so gen_stored.py can import it under the library of 60c0b41. The sizes of the tests
are the named constants below."""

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

COMMIT     = '60c0b41'
BACKENDS   = ['numpy', 'torch']
CONFIGS    = [('numpy', 'manual'), ('numpy', 'auto'), ('torch', 'manual'), ('torch', 'auto')]
CONFIG_IDS = ['-'.join(c) for c in CONFIGS]
METHODS    = ['start_cache', 'stop_cache', 'cached_length']
THREAD_ENV = {'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4'}

# ------------------------------------------------------------------ sizes
# a model for the generation tests: small, so that many generations are cheap; max_length 6 is crossed by the prompts and the runs below
GEN = dict(vocab_size = 7, max_length = 6, embedding_dim = 8, num_layers = 2, num_heads = 2, units = 8)
# the model of the whole-model passes (AC-05): length 8, so that there is room for uneven cuts
WHOLE = dict(vocab_size = 7, max_length = 8, embedding_dim = 8, num_layers = 2, num_heads = 2, units = 8)
WEIGHT_SCALE = 0.6

# the GPT configurations: every positional value, experts and tie_weights, dropout (off in generate)
GPT_CASES = {
    'learned'                : dict(positional = 'learned'),
    'sinusoidal_rms'         : dict(positional = 'sinusoidal', normalization = 'rms'),
    'rotary'                 : dict(positional = 'rotary'),
    'rotary_experts_tied'    : dict(positional = 'rotary', num_experts = 3, expert_top_k = 2, tie_weights = True),
    'learned_experts'        : dict(positional = 'learned', num_experts = 2),
    'sinusoidal_dropout_tied': dict(positional = 'sinusoidal', dropout = 0.3, tie_weights = True),
}
GPT_IDS = list(GPT_CASES)

# the cuts of a sequence of 7 positions (spec section 8): at once, one at a time, uneven, a first piece of length 1
CUT_TOTAL = 7
CUTS      = {'whole': [7], 'singles': [1] * 7, 'uneven': [2, 3, 2], 'first_one': [1, 6], 'two_three': [2, 5], 'three_one_three': [3, 1, 3]}
# attention layers: (heads, features, rotary)
MHA_SHAPES = [(1, 4, False), (1, 4, True), (2, 8, False), (2, 8, True), (4, 16, True), (3, 12, True), (2, 12, True), (2, 6, False)]
MHA_IDS    = ['h{}d{}{}'.format(h, d, 'r' if r else '') for h, d, r in MHA_SHAPES]
BUILT_LEN  = 6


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


def arr(a):
    """ a numpy array as an array of the active backend, in the active floatx """
    from ztlearn import backend as B
    return B.asarray(np.asarray(a), dtype = B.floatx())


def tok(a):
    """ integer tokens (numpy or list) as an int64 array of the active backend """
    from ztlearn import backend as B
    return B.asarray(np.asarray(a, dtype = np.int64), dtype = 'int64')


def dtype_name(x):
    return to_np(x).dtype.name


def assert_close(got, ref, atol, label = ''):
    g, r = to_np(got), np.asarray(ref)
    assert g.shape == r.shape, '{} shape {} != {}'.format(label, g.shape, r.shape)
    assert np.all(np.isfinite(g)), '{} has non-finite values'.format(label)
    assert np.allclose(g.astype(np.float64), r.astype(np.float64), rtol = 0.0, atol = atol), \
        '{} max abs diff {:.3g}'.format(label, float(np.max(np.abs(g.astype(np.float64) - r.astype(np.float64)))) if g.size else 0.0)


def tokens_np(n, t, vocab, seed = 3):
    return np.random.RandomState(seed).randint(0, vocab, (n, t)).astype(np.int64)


# ------------------------------------------------------------------ weights and inputs from formulas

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


def seed_random(model, seed = 7, scale = WEIGHT_SCALE):
    """ every parameter gets seeded numpy values keyed by its name (gains are 1 + uniform): same names, same values on any backend """
    from ztlearn import backend as B
    for p in model.parameters():
        rng = np.random.RandomState((seed * 7919 + zlib.crc32(p.name.encode())) % (2 ** 32))
        a   = rng.uniform(-scale, scale, tuple(p.value.shape))
        if p.name.endswith('gamma'):
            a = a + 1.0
        p.value[...] = B.asarray(a, dtype = B.dtype(p.value))


def param_values(model):
    return {p.name: to_np(p.value) for p in model.parameters()}


def same_values(a, b):
    return sorted(a) == sorted(b) and all(np.array_equal(a[n], b[n]) for n in a)


def short(p):
    return p.name.split('/', 1)[1]


# ------------------------------------------------------------------ layers

def make_mha(heads = 2, dim = 8, built_len = BUILT_LEN, causal = True, rotary = False, name = 'att', seed = None):
    """ a built MultiHeadAttention named `name`; weights from the closed formula (seed None) or seeded values keyed by name """
    from ztlearn.dl.layers import MultiHeadAttention
    layer = MultiHeadAttention(heads, causal = causal, rotary = rotary)
    layer.name = name
    layer.build((built_len, dim))
    set_formula(layer) if seed is None else seed_random(layer, seed)
    return layer


def make_pos(kind, dim = 8, max_length = 6, built_len = 4, name = 'pos'):
    """ a built PositionalEmbedding(max_length) or PositionalEncoding, weights from the closed formula """
    from ztlearn.dl.layers import PositionalEmbedding, PositionalEncoding
    layer = PositionalEmbedding(max_length) if kind == 'learned' else PositionalEncoding()
    layer.name = name
    layer.build((built_len, dim))
    set_formula(layer)
    return layer


def gpt_class():
    from ztlearn.dl.models import GPT
    return GPT


def make_gpt(case = 'learned', base = None, seed = 5, **kwargs):
    """ a GPT of the sizes `base` (default GEN) and the configuration GPT_CASES[case], seeded weights, compiled (so that fit works) """
    sizes = dict(GEN if base is None else base)
    sizes.update(GPT_CASES[case])
    sizes.update(kwargs)
    model = gpt_class()(**sizes)
    model.compile(optimizer = optimizer())
    seed_random(model, seed)
    return model


def optimizer(lr = 0.01, name = 'adam'):
    from ztlearn.optimizers import register_opt
    return register_opt(optimizer_name = name, lr = lr)


def cache_layers(model):
    """ the layers of the model (nested layers included) that have the incremental mode """
    return [l for l in model.all_layers() if hasattr(l, 'start_cache')]


def expected_cache_layers(case, base = None):
    """ how many layers of the model have the mode: every attention sublayer and the positional layer of learned and sinusoidal """
    sizes = dict(GEN if base is None else base)
    return sizes['num_layers'] + (0 if GPT_CASES[case]['positional'] == 'rotary' else 1)


def lengths(model):
    return [l.cached_length for l in cache_layers(model)]


def all_off(model):
    """ True when every layer of the model that has the mode reports it off (cached_length is None) """
    return all(l.cached_length is None for l in cache_layers(model))


def attention_of(model):
    from ztlearn.dl.layers import MultiHeadAttention
    return [l for l in model.all_layers() if isinstance(l, MultiHeadAttention)]


def feed_pieces(layer_or_model, x, cuts, forward = None):
    """ feed x (N, T, ...) along axis 1 in pieces of the given sizes; returns the list of outputs (numpy). The caller starts the mode """
    out, pos = [], 0
    fwd = forward or (lambda piece: layer_or_model.forward(piece, False))
    for c in cuts:
        out.append(to_np(fwd(x[:, pos:pos + c])))
        pos += c
    assert pos == x.shape[1], (pos, x.shape)
    return out


# ------------------------------------------------------------------ passes of a layer (the mode off) for the stored comparisons

def manual_pass(layer, x, r):
    """ forward (training) and the hand-written backward with the incoming gradient r: (output, input gradient, {short name: parameter
    gradient}) as numpy """
    for p in layer.parameters():
        p.grad = None
    out = to_np(layer.forward(arr(x), True))
    dx  = to_np(layer.backward(arr(r)))
    return out, dx, {short(p): (None if p.grad is None else to_np(p.grad)) for p in layer.parameters()}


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


# ------------------------------------------------------------------ observing generate

def spy_forward(model, record = None):
    """ wrap model.forward (an instance attribute) so that every call records (input shape, input values, training flag, the cached_length
    of every layer that has the mode, read before the call). Returns the list of records; call restore(model) to remove the wrapper """
    calls    = [] if record is None else record
    original = model.forward

    def spy(inputs, training = False):
        calls.append({'shape': tuple(to_np(inputs).shape), 'values': to_np(inputs), 'training': training, 'lengths': lengths(model)})
        return original(inputs, training)

    model.forward = spy
    return calls


def restore(model):
    model.__dict__.pop('forward', None)


def count_draws(B):
    """ the next draws of the backend generator (a probe of its state) """
    return to_np(B.uniform(0.0, 1.0, (4,), dtype = 'float64')).tolist()


# ------------------------------------------------------------------ module scanners for the static tests

STDLIB = set(sys.stdlib_module_names)


def read(path):
    with open(path, encoding = 'utf-8') as f:
        return f.read()


def whole_word(name):
    return re.compile(r'(?<![A-Za-z0-9_])' + name + r'(?![A-Za-z0-9_])')
