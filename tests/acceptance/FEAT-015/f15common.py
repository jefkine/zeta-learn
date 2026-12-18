# -*- coding: utf-8 -*-
"""Shared helpers of the FEAT-015 acceptance tests. Only the public interface of the library is used. Expected values come from the spec
(section 4): the compositions of the sublayers of EncoderDecoder are written here from the layer's own sublayers (those layers were verified by
earlier tasks), a decoding loop is written with the model's forward, finite differences, agreement of modes and backends, the token choice of GPT
for the same logits and seed, and stored values taken from commit 5182212 (gen_stored.py). numpy is used here to build inputs and to compare
(allowed in tests); torch is imported lazily. Nothing in this file imports ztlearn at module level, so gen_stored.py can import it under the
library of 5182212. The sizes of the tests are the named constants below."""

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

COMMIT      = '5182212'
BACKENDS    = ['numpy', 'torch']
CONFIGS     = [('numpy', 'manual'), ('numpy', 'auto'), ('torch', 'manual'), ('torch', 'auto')]
CONFIG_IDS  = ['-'.join(c) for c in CONFIGS]
WEIGHT_SCALE = 0.6

EXAMPLE_DIR = os.path.join(ROOT, 'examples', 'text', 'seq2seq')
EXAMPLE     = os.path.join(EXAMPLE_DIR, 'seq2seq_transformer.py')

# ------------------------------------------------------------------ model sizes (spec section 8)
# sv, tv: source and target vocabularies; s, t: source and target lengths (the model is built on s + t); d: embedding_dim; layers, heads;
# units, act, norm, pos, dropout; n: batch size of the test; ts: the numbers of target tokens of a shorter pass
CASES = {
    'equal_learned_layer' : dict(sv = 7, tv = 7, s = 4, t = 4, d = 8,  layers = 1, heads = 2, units = None, act = 'gelu', norm = 'layer', pos = 'learned',    dropout = 0.0, n = 3, ts = (1, 2, 4)),
    'long_source_rms_sin' : dict(sv = 9, tv = 6, s = 5, t = 3, d = 8,  layers = 2, heads = 4, units = 12,   act = 'relu', norm = 'rms',   pos = 'sinusoidal', dropout = 0.0, n = 2, ts = (1, 3)),
    'long_target_h1'      : dict(sv = 5, tv = 8, s = 3, t = 6, d = 4,  layers = 2, heads = 1, units = 6,    act = 'gelu', norm = 'layer', pos = 'sinusoidal', dropout = 0.0, n = 2, ts = (1, 4, 6)),
    'target_length_1'     : dict(sv = 6, tv = 5, s = 4, t = 1, d = 8,  layers = 1, heads = 2, units = None, act = 'gelu', norm = 'layer', pos = 'learned',    dropout = 0.0, n = 3, ts = (1,)),
    'dropout_batch_1'     : dict(sv = 7, tv = 7, s = 3, t = 3, d = 8,  layers = 2, heads = 2, units = None, act = 'gelu', norm = 'rms',   pos = 'learned',    dropout = 0.3, n = 1, ts = (2, 3)),
}
CASE_IDS = list(CASES)

# the smaller models of the gradient checks (finite differences touch every parameter)
GRAD_CASES = {
    'g_learned_layer' : dict(sv = 6, tv = 5, s = 3, t = 3, d = 4, layers = 2, heads = 2, units = None, act = 'gelu', norm = 'layer', pos = 'learned',    dropout = 0.0, n = 2, ts = (3,)),
    'g_sin_rms_units' : dict(sv = 5, tv = 6, s = 3, t = 2, d = 4, layers = 2, heads = 1, units = 6,    act = 'gelu', norm = 'rms',   pos = 'sinusoidal', dropout = 0.0, n = 2, ts = (2,)),
}
GRAD_IDS = list(GRAD_CASES)


# ------------------------------------------------------------------ AC-05: the sorting task (tunable before the lock)
# source: DIGITS random digits (0..9); target: the same digits in ascending order; the decoder starts from START (a token that is not a digit).
# Model: Transformer(10, 11, DIGITS, DIGITS, EMB, BLOCKS, HEADS), sparse_categorical_crossentropy, adam, float32, numpy, manual.
SORT_DIGITS, SORT_START      = 4, 10
SORT_EMB, SORT_BLOCKS, SORT_HEADS = 32, 2, 4
SORT_TRAIN, SORT_VALID       = 3000, 300
SORT_EPOCHS, SORT_BATCH, SORT_LR = 12, 32, 0.003
SORT_SEED, SORT_DATA_SEED, SORT_VALID_SEED = 5, 71, 72
SORT_EXACT_MIN               = 0.9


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


def ints(a):
    """ integer tokens (numpy) as an int64 array of the active backend """
    from ztlearn import backend as B
    return B.asarray(np.asarray(a), dtype = 'int64')


def floats(a):
    """ integer tokens as the floating array that Trainer passes to the model """
    from ztlearn import backend as B
    return B.asarray(np.asarray(a), dtype = B.floatx())


def arr(a):
    from ztlearn import backend as B
    return B.asarray(np.asarray(a), dtype = B.floatx())


def assert_close(got, ref, atol, label = ''):
    g, r = to_np(got), np.asarray(ref)
    assert g.shape == r.shape, '{} shape {} != {}'.format(label, g.shape, r.shape)
    assert np.all(np.isfinite(g)), '{} has non-finite values'.format(label)
    assert np.allclose(g.astype(np.float64), r.astype(np.float64), rtol = 0.0, atol = atol), \
        '{} max abs diff {:.3g}'.format(label, float(np.max(np.abs(g.astype(np.float64) - r.astype(np.float64)))) if g.size else 0.0)


def assert_rel(got, ref, tol, label = ''):
    """ max |got - ref| <= tol * max(1, max |ref|): a relative tolerance on the scale of the array (floor 1, so that near-zero arrays are fine) """
    g, r = to_np(got).astype(np.float64), np.asarray(ref, dtype = np.float64)
    assert g.shape == r.shape, '{} shape {} != {}'.format(label, g.shape, r.shape)
    assert np.all(np.isfinite(g)), '{} has non-finite values'.format(label)
    scale = max(1.0, float(np.max(np.abs(r)))) if r.size else 1.0
    err   = float(np.max(np.abs(g - r))) if g.size else 0.0
    assert err <= tol * scale, '{} max abs diff {:.3g} > {:g} * {:.3g}'.format(label, err, tol, scale)


# ------------------------------------------------------------------ weights and inputs from formulas

def formula_values(name, shape):
    """ 0.5 * sin(0.37 * k + phase(name)) for the flat index k = 1, 2, ...; gains (names ending in gamma) are 1 + 0.4 * that """
    size  = int(np.prod(shape))
    k     = np.arange(size, dtype = np.float64) + 1.0
    phase = (zlib.crc32(name.encode()) % 1000) / 100.0
    a     = 0.5 * np.sin(0.37 * k + phase)
    if name.endswith('gamma'):
        a = 1.0 + 0.4 * a
    return a.reshape(tuple(shape))


def formula_input(shape, phase = 0.0, scale = 1.0):
    """ scale * sin(0.53 k + phase) + 0.2 cos(1.3 k) over the flat index k """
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


def put(model, name, array):
    from ztlearn import backend as B
    for p in model.parameters():
        if p.name == name:
            p.value[...] = B.asarray(np.asarray(array, dtype = np.float64), dtype = B.dtype(p.value))
            return
    raise AssertionError('no parameter {} in {}'.format(name, [p.name for p in model.parameters()]))


def param_values(model):
    return {p.name: to_np(p.value) for p in model.parameters()}


def same_values(a, b):
    return sorted(a) == sorted(b) and all(np.array_equal(a[n], b[n]) for n in a)


# ------------------------------------------------------------------ models and layers

def model_args(case):
    return (case['sv'], case['tv'], case['s'], case['t'], case['d'], case['layers'], case['heads'])


def model_kwargs(case):
    return dict(units = case['units'], activation = case['act'], dropout = case['dropout'], normalization = case['norm'], positional = case['pos'])


def make_model(case, seed = 7, compile_it = True, random_weights = True, **overrides):
    """ a Transformer of the case with weights seeded by parameter name; compiled with adam unless compile_it is false """
    from ztlearn.dl.models import Transformer
    kwargs = model_kwargs(case)
    kwargs.update(overrides)
    model = Transformer(*model_args(case), **kwargs)
    if random_weights:
        seed_random(model, seed)
    if compile_it:
        model.compile(optimizer = optimizer())
    return model


def make_layer(case, name = 'ed', seed = 7, **overrides):
    """ a built EncoderDecoder named `name`, on the shape (s + t,), weights seeded by name """
    from ztlearn.dl.layers import EncoderDecoder
    kwargs = model_kwargs(case)
    kwargs.update(overrides)
    layer = EncoderDecoder(case['sv'], case['tv'], case['s'], case['d'], case['layers'], case['heads'], **kwargs)
    layer.name = name
    layer.build((case['s'] + case['t'],))
    seed_random(layer, seed)
    return layer


def optimizer(lr = 0.01, name = 'adam'):
    from ztlearn.optimizers import register_opt
    return register_opt(optimizer_name = name, lr = lr)


def token_arrays(case, n = None, seed = 3):
    """ (source (n, s), decoder inputs (n, t)) int64 numpy arrays, source values below sv and decoder input values below tv """
    n   = case['n'] if n is None else n
    rng = np.random.RandomState(seed)
    return rng.randint(0, case['sv'], (n, case['s'])).astype(np.int64), rng.randint(0, case['tv'], (n, case['t'])).astype(np.int64)


def joined(case, n = None, seed = 3):
    src, tgt = token_arrays(case, n, seed)
    return np.concatenate([src, tgt], axis = 1)


def labels_for(case, n = None, seed = 4):
    n = case['n'] if n is None else n
    return np.random.RandomState(seed).randint(0, case['tv'], (n, case['t'])).astype(np.int64)


def parts(layer):
    """ short name -> sublayer of an EncoderDecoder, in registration order """
    return {s.name.split('/')[-1]: s for s in layer.sublayers()}


def indexed(layer, prefix):
    """ the sublayers named <prefix>_1 .. <prefix>_n, in order """
    p = parts(layer)
    found = sorted((int(m.group(1)), v) for k, v in p.items() for m in [re.match(r'^' + prefix + r'_(\d+)$', k)] if m)
    assert [i for i, _ in found] == list(range(1, len(found) + 1)), [i for i, _ in found]
    return [v for _, v in found]


# ------------------------------------------------------------------ the compositions of section 4, from the layer's own sublayers

def ref_encode(layer, source, training = False):
    """ encoder_norm(encoder_n(... encoder_1(source_positions(source_embedding(source))))) """
    p = parts(layer)
    h = p['source_positions'].forward(p['source_embedding'].forward(source, training), training)
    for block in indexed(layer, 'encoder'):
        h = block.forward(h, training)
    return p['encoder_norm'].forward(h, training)


def ref_decode(layer, target, memory, training = False):
    """ h = target_positions(target_embedding(target)), then h = decoder_i([h, memory]) for each i """
    p = parts(layer)
    h = p['target_positions'].forward(p['target_embedding'].forward(target, training), training)
    for block in indexed(layer, 'decoder'):
        h = block.forward([h, memory], training)
    return h


def ref_forward(layer, tokens, source_length, training = False):
    return ref_decode(layer, tokens[:, source_length:], ref_encode(layer, tokens[:, :source_length], training), training)


def ref_logits(model, tokens, source_length):
    """ the model's logits: the composition of the first layer, then the model's two last layers """
    h = ref_forward(model.layers[0], tokens, source_length)
    for layer in model.layers[1:]:
        h = layer.forward(h, False)
    return h


# ------------------------------------------------------------------ gradients

def int_grads(model, x, y):
    """ (loss, {parameter name: gradient}) of the engine of the active mode for one batch of integer tokens and labels, as Trainer passes them """
    from ztlearn import backend as B
    from ztlearn.differentiation import get_engine
    engine = get_engine()
    data   = B.asarray(np.array(x), dtype = B.floatx())
    label  = B.asarray(np.array(y), dtype = model.objective.label_dtype or B.floatx())
    loss, _ = engine.gradients(model, model.objective, data, label)
    grads  = {p.name: to_np(p.grad) for p in model.parameters() if p.trainable and p.grad is not None}
    for p in model.parameters():
        p.grad = None
    engine.release(model)
    return float(loss), grads


def loss_value(model, x, y):
    """ the loss that the engine reports, with no gradient: objective.forward on the logits of an evaluation pass, averaged over the batch """
    from ztlearn import backend as B
    pred = model.forward(B.asarray(np.array(x), dtype = B.floatx()), False)
    return float(B.mean(model.objective.forward(pred, B.asarray(np.array(y), dtype = model.objective.label_dtype or B.floatx()))))


def sample_indices(size, name, limit = 40, count = 6):
    if size <= limit:
        return list(range(size))
    rng = np.random.RandomState(zlib.crc32(name.encode()) % (2 ** 32))
    return sorted(set([0, size - 1] + rng.choice(size, count, replace = False).tolist()))


def fd_entries(scalar_fn, p, indices, h = 1e-6):
    """ central differences of scalar_fn() with respect to the entries `indices` (flat) of parameter p (float64) """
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


# ------------------------------------------------------------------ traced values

def traced_values(model):
    """ names of layer attributes (all layers, sublayers included; values inside lists, tuples and dicts too) and parameter values and
    gradients that hold a traced value: a numpy-tape Variable, or a torch tensor that requires grad or has a grad_fn """
    from ztlearn import autodiff
    bad = []

    def walk(value, where):
        if isinstance(value, autodiff.Variable):
            bad.append(where)
        elif hasattr(value, 'requires_grad') and hasattr(value, 'grad_fn') and (value.requires_grad or value.grad_fn is not None):
            bad.append(where)
        elif isinstance(value, (list, tuple)):
            for i, item in enumerate(value):
                walk(item, '{}[{}]'.format(where, i))
        elif isinstance(value, dict):
            for key, item in value.items():
                walk(item, '{}[{!r}]'.format(where, key))

    for layer in model.all_layers():
        for key, value in vars(layer).items():
            walk(value, '{}.{}'.format(layer.name, key))
    for p in model.parameters():
        walk(p.value, p.name + '.value')
        walk(p.grad, p.name + '.grad')
    return bad


# ------------------------------------------------------------------ decoding

def py_argmax(row):
    """ the index of the largest value, the first one on a tie """
    best = 0
    for i, v in enumerate(row):
        if v > row[best]:
            best = i
    return best


def last_logits(model, source, tokens):
    """ the logits of the last position of the model's forward on [source, tokens] (numpy), no dropout """
    x = np.concatenate([np.asarray(source), np.asarray(tokens)], axis = 1).astype(np.int64)
    return to_np(model.forward(ints(x), False))[:, -1, :]


def ref_translate_greedy(model, source, start_token, new_tokens):
    """ the loop of section 4 with temperature 0, written with the model's forward: feed the source and the tokens so far, take the last
    position, the first largest logit; returns an int64 (N, new_tokens) array """
    source = np.asarray(source)
    tokens = np.full((source.shape[0], 1), start_token, dtype = np.int64)
    for _ in range(new_tokens):
        nxt    = np.array([py_argmax(r) for r in last_logits(model, source, tokens).tolist()], dtype = np.int64)
        tokens = np.concatenate([tokens, nxt[:, None]], axis = 1)
    return tokens[:, 1:]


def ref_translate_with(model, source, start_token, new_tokens, choose):
    """ the same loop with a chooser: choose(logits as a backend array) -> backend int64 array (N,) """
    from ztlearn import backend as B
    source = np.asarray(source)
    tokens = np.full((source.shape[0], 1), start_token, dtype = np.int64)
    for _ in range(new_tokens):
        x      = ints(np.concatenate([source, tokens], axis = 1))
        logits = model.forward(x, False)[:, -1, :]
        nxt    = to_np(choose(logits)).astype(np.int64)
        tokens = np.concatenate([tokens, nxt[:, None]], axis = 1)
    return tokens[:, 1:]


def make_gpt(vocab):
    """ a GPT whose token choice (greedy, sample) is applied to given logits; its own weights are not used """
    from ztlearn.dl.models import GPT
    return GPT(vocab_size = vocab, max_length = 2, embedding_dim = 2, num_layers = 1, num_heads = 1)


def spy_instance(obj, name, log):
    """ replace obj.<name> by a wrapper that records (args, result) in log; returns a function that removes the wrapper """
    original = getattr(obj, name)

    def wrapper(*args, **kwargs):
        result = original(*args, **kwargs)
        log.append((args, kwargs, result))
        return result

    setattr(obj, name, wrapper)

    def restore():
        if name in vars(obj):
            delattr(obj, name)

    return restore


# ------------------------------------------------------------------ the sorting task

def sort_data(n, seed, digits = SORT_DIGITS):
    src = np.random.RandomState(seed).randint(0, 10, (n, digits)).astype(np.int64)
    return src, np.sort(src, axis = 1)


# ------------------------------------------------------------------ reading files

STDLIB = set(sys.stdlib_module_names)


def read(path):
    with open(path, encoding = 'utf-8') as f:
        return f.read()


def whole_word(name):
    return re.compile(r'(?<![A-Za-z0-9_])' + name + r'(?![A-Za-z0-9_])')


# ------------------------------------------------------------------ passes of the unchanged layers and models (AC-10)

GPT_SIZES = dict(vocab_size = 5, max_length = 4, embedding_dim = 4, num_layers = 2, num_heads = 2, units = 8)
GPT_CASES = {'learned'            : dict(positional = 'learned'),
             'sinusoidal_rms'     : dict(positional = 'sinusoidal', normalization = 'rms'),
             'rotary'             : dict(positional = 'rotary'),
             'rotary_experts_tied': dict(positional = 'rotary', num_experts = 2, expert_top_k = 1, tie_weights = True)}
LAYER_CASES = ['block_layer_causal', 'block_noncausal_units', 'decoder_causal_layer', 'decoder_rms_units', 'cross_h2']
LAYER_N, LAYER_T, LAYER_S, LAYER_D, LAYER_C = 2, 4, 5, 8, 6


def build_stored_layer(case):
    """ one of the LAYER_CASES: a built layer named lyr, weights from the closed formula; returns (layer, input: array or pair of arrays) """
    from ztlearn.dl.layers import TransformerBlock, DecoderBlock, CrossAttention
    pair = [(LAYER_T, LAYER_D), (LAYER_S, LAYER_C)]
    if case == 'block_layer_causal':
        layer, built = TransformerBlock(2, causal = True), (LAYER_T, LAYER_D)
    elif case == 'block_noncausal_units':
        layer, built = TransformerBlock(4, units = 12, causal = False, normalization = 'rms'), (LAYER_T, LAYER_D)
    elif case == 'decoder_causal_layer':
        layer, built = DecoderBlock(2), pair
    elif case == 'decoder_rms_units':
        layer, built = DecoderBlock(4, units = 12, activation = 'relu', causal = False, normalization = 'rms'), pair
    else:
        layer, built = CrossAttention(2), pair
    layer.name = 'lyr'
    layer.build(built)
    set_formula(layer)
    x = formula_input((LAYER_N, LAYER_T, LAYER_D), 0.3, 1.2)
    if case.startswith('block'):
        return layer, [x]
    return layer, [x, formula_input((LAYER_N, LAYER_S, LAYER_C), 2.0, 1.0)]


def stored_pass(layer, inputs, upstream):
    """ forward (training) and hand-written backward: (output, [input gradients], {short name: parameter gradient}) as numpy """
    for p in layer.parameters():
        p.grad = None
    given = arr(inputs[0]) if len(inputs) == 1 else [arr(a) for a in inputs]
    out   = to_np(layer.forward(given, True))
    res   = layer.backward(arr(upstream))
    res   = [res] if len(inputs) == 1 else list(res)
    grads = {p.name[len(layer.name) + 1:]: (None if p.grad is None else to_np(p.grad)) for p in layer.parameters()}
    return out, [to_np(r) for r in res], grads


def gpt_tokens(vocab, length, n = 3):
    x = [[(3 * i + 2 * t + 1) % vocab for t in range(length)] for i in range(n)]
    y = [[(4 * i + 3 * t + 2) % vocab for t in range(length)] for i in range(n)]
    return x, y
