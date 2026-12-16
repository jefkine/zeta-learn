# -*- coding: utf-8 -*-
"""Shared helpers of the FEAT-007 acceptance tests. Only the public interface of the library is used. numpy is used here to build
inputs and to compare (allowed in tests); the EXPECTED values come from the spec: the layers of section 4 assembled by hand in a plain
Sequential (those layers are pinned by FEAT-003, FEAT-005 and FEAT-006), and plain-Python loops over the logits (generation, top-k,
softmax) written from the pseudo-code of section 4. torch is imported lazily.

The settings of the AC-04 task are the named constants below, so that they can be tuned before the lock."""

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
POSITIONALS    = ['learned', 'sinusoidal']
NORMALIZATIONS = ['layer', 'rms']

# ------------------------------------------------------------------ sizes
# the model of the structure, forward and persistence tests (section 5: GPT(10, 8, 16, 2, 4))
SMALL = dict(vocab_size = 10, max_length = 8, embedding_dim = 16, num_layers = 2, num_heads = 4)
# the model of the generation tests: small, so that thousands of draws are cheap
GEN   = dict(vocab_size = 7, max_length = 6, embedding_dim = 8, num_layers = 2, num_heads = 2)
LOGIT_SCALE = 6.0   # the final Dense weights of the generation model are multiplied by this: the logits are far apart
GAP_MIN     = 0.1   # the smallest distance between the two largest logits that the greedy-versus-0.01 test accepts

# ------------------------------------------------------------------ AC-04: the task, the model and the training (tunable before the lock)
# task: cyclic counting from a random start, x[t] = (start + t) mod VOCAB, y[t] = x[t + 1]: the next token is determined by the
# current one. Model: GPT(VOCAB, SEQ, EMB, BLOCKS, HEADS), loss 'sparse_categorical_crossentropy', adam, float64.
VOCAB, SEQ, EMB, HEADS, BLOCKS = 10, 8, 16, 2, 2
TRAIN_N, EVAL_N                = 128, 128
TRAIN_SEED, EVAL_SEED          = 71, 72
EPOCHS, BATCH, LR              = 8, 32, 0.01
MODEL_SEED, SHUFFLE_SEED       = 41, 5
ACCURACY_MIN                   = 0.9    # held-out next-token accuracy a correct implementation reaches, with both positional layers
PROMPT_LEN, NEW_TOKENS         = 3, 10  # greedy continuation of held-out prompts (more new tokens than SEQ: the window slides)

BLOCK_PARTS_LAYER = ['norm_1/gamma', 'norm_1/beta', 'attention/query/weights', 'attention/query/bias', 'attention/key/weights',
                     'attention/key/bias', 'attention/value/weights', 'attention/value/bias', 'attention/output/weights',
                     'attention/output/bias', 'norm_2/gamma', 'norm_2/beta', 'feed_forward/hidden/weights', 'feed_forward/hidden/bias',
                     'feed_forward/output/weights', 'feed_forward/output/bias']
BLOCK_PARTS_RMS   = [p for p in BLOCK_PARTS_LAYER if not p.endswith('/beta')]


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


def assert_close(got, ref, atol, label = ''):
    g, r = to_np(got), np.asarray(ref)
    assert g.shape == r.shape, '{} shape {} != {}'.format(label, g.shape, r.shape)
    assert np.all(np.isfinite(g)), '{} has non-finite values'.format(label)
    assert np.allclose(g.astype(np.float64), r.astype(np.float64), rtol = 0.0, atol = atol), \
        '{} max abs diff {:.3g}'.format(label, float(np.max(np.abs(g.astype(np.float64) - r.astype(np.float64)))) if g.size else 0.0)


# ------------------------------------------------------------------ models

def gpt_class():
    from ztlearn.dl.models import GPT
    return GPT


def make_gpt(**kwargs):
    """ GPT with the sizes of SMALL, overridden by kwargs """
    sizes = dict(SMALL)
    sizes.update(kwargs)
    return gpt_class()(**sizes)


def reference_model(vocab_size, max_length, embedding_dim, num_layers, num_heads, units = None, activation = 'gelu', dropout = 0.0,
                    normalization = 'layer', positional = 'learned', init_method = 'glorot_uniform', layer_prefix = ''):
    """ the layers of section 4, added by hand to a plain Sequential, in the order of the table """
    from ztlearn.dl.layers import Embedding, PositionalEmbedding, PositionalEncoding, Dropout, TransformerBlock
    from ztlearn.dl.layers import LayerNormalization, RMSNorm, Dense
    from ztlearn.dl.models import Sequential
    model = Sequential(init_method = init_method, layer_prefix = layer_prefix)
    model.add(Embedding(vocab_size, embedding_dim, input_length = max_length))
    model.add(PositionalEmbedding(max_length) if positional == 'learned' else PositionalEncoding())
    if dropout > 0:
        model.add(Dropout(dropout))
    for _ in range(num_layers):
        model.add(TransformerBlock(num_heads, units, activation, dropout, causal = True, normalization = normalization))
    model.add(LayerNormalization() if normalization == 'layer' else RMSNorm())
    model.add(Dense(vocab_size))
    return model


def seed_random(model, seed = 7, scale = 0.5):
    """ every parameter (biases and gains too) gets seeded numpy values keyed by its name: gains are 1 + uniform, the rest uniform in
    (-scale, scale). The same names give the same values in any model and on any backend """
    from ztlearn import backend as B
    for p in model.parameters():
        rng = np.random.RandomState((seed * 7919 + zlib.crc32(p.name.encode())) % (2 ** 32))
        a   = rng.uniform(-scale, scale, tuple(p.value.shape))
        if p.name.endswith('gamma'):
            a = a + 1.0
        p.value[...] = B.asarray(a, dtype = B.dtype(p.value))


def seed_task(model, seed = MODEL_SEED):
    """ training-friendly values keyed by name: gains ones, shifts and biases zeros, the token and position tables standard normal, other
    weights Glorot uniform. The same names give the same values on every backend """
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


def put(model, name, array):
    from ztlearn import backend as B
    for p in model.parameters():
        if p.name == name:
            p.value[...] = B.asarray(np.asarray(array, dtype = np.float64), dtype = B.dtype(p.value))
            return
    raise AssertionError('no parameter {} in {}'.format(name, [p.name for p in model.parameters()]))


def gen_model(seed = 7, scale = 0.8, **kwargs):
    """ GPT of the sizes GEN with seeded random weights and large logits; the current backend and floatx """
    sizes = dict(GEN)
    sizes.update(kwargs)
    model = gpt_class()(**sizes)
    seed_random(model, seed, scale)
    prefix = sizes.get('layer_prefix', '')
    for p in model.parameters():
        if p.name == prefix + 'dense_1/weights':
            p.value[...] = p.value * LOGIT_SCALE
    return model


def fixed_logit_model(logits, **kwargs):
    """ GPT of the sizes GEN whose output is the same logits at every position of every input: the final Dense weights are zero and its
    bias is `logits` """
    model = gen_model(**kwargs)
    prefix = kwargs.get('layer_prefix', '')
    put(model, prefix + 'dense_1/weights', np.zeros((GEN['embedding_dim'], len(logits))))
    put(model, prefix + 'dense_1/bias', np.asarray(logits, dtype = np.float64).reshape(1, -1))
    return model


def param_values(model):
    return {p.name: to_np(p.value) for p in model.parameters()}


def optimizer(lr = 0.01, name = 'adam'):
    from ztlearn.optimizers import register_opt
    return register_opt(optimizer_name = name, lr = lr)


def expected_names(num_layers = 2, positional = 'learned', normalization = 'layer', prefix = ''):
    parts = BLOCK_PARTS_LAYER if normalization == 'layer' else BLOCK_PARTS_RMS
    names = [prefix + 'embedding_1/weights']
    if positional == 'learned':
        names.append(prefix + 'positionalembedding_1/weights')
    for b in range(1, num_layers + 1):
        names += ['{}transformerblock_{}/{}'.format(prefix, b, part) for part in parts]
    if normalization == 'layer':
        names += [prefix + 'layernormalization_1/gamma', prefix + 'layernormalization_1/beta']
    else:
        names.append(prefix + 'rmsnorm_1/gamma')
    return sorted(names + [prefix + 'dense_1/weights', prefix + 'dense_1/bias'])


def tokens_np(n, t, vocab, seed = 3):
    return np.random.RandomState(seed).randint(0, vocab, (n, t)).astype(np.int64)


# ------------------------------------------------------------------ plain-Python references (section 4)

def py_argmax(row):
    """ the index of the largest value, the first one on a tie """
    best = 0
    for i, v in enumerate(row):
        if v > row[best]:
            best = i
    return best


def kept_indices(row, k):
    """ the indices of the logits that are >= the k-th largest logit of the row """
    kth = sorted(row, reverse = True)[min(k, len(row)) - 1]
    return [i for i, v in enumerate(row) if v >= kth]


def softmax_kept(row, temperature, k):
    """ softmax(kept logits / temperature) over the kept indices, 0 for the others """
    kept = kept_indices(row, k)
    top  = max(row[i] for i in kept) / temperature
    e    = {i: math.exp(row[i] / temperature - top) for i in kept}
    z    = math.fsum(e.values())
    return [e[i] / z if i in e else 0.0 for i in range(len(row))]


def window_start(length, max_length):
    return length - max_length if length > max_length else 0


def last_logits(model, rows, max_length, start_fn = None):
    """ the logits of the last position of the context window of each row (lists of ints), by the model's own forward; the window starts
    at window_start(length, max_length) unless start_fn is given """
    start = (start_fn or window_start)(len(rows[0]), max_length)
    ctx   = np.array([r[start:] for r in rows], dtype = np.int64)
    return to_np(model.forward(ctx, training = False))[:, -1, :].tolist()


def ref_generate_greedy(model, prompt, new_tokens, max_length, start_fn = None):
    """ the reference loop of section 4 with temperature 0: crop to the last max_length tokens, forward, last position, first index of the
    largest logit. prompt: 1-D or 2-D lists / arrays; returns an int64 array of the same rank """
    arr  = np.asarray(prompt)
    rows = [[int(v) for v in r] for r in (arr.reshape(1, -1) if arr.ndim == 1 else arr)]
    for _ in range(new_tokens):
        nxt = [py_argmax(r) for r in last_logits(model, rows, max_length, start_fn)]
        rows = [r + [t] for r, t in zip(rows, nxt)]
    out = np.array(rows, dtype = np.int64)
    return out[0] if arr.ndim == 1 else out


def as_prompt(kind, rows):
    """ a prompt as a list, a numpy array or a backend array; rows is a list of lists of ints or a flat list """
    from ztlearn import backend as B
    if kind == 'list':
        return [list(r) for r in rows] if isinstance(rows[0], (list, tuple)) else list(rows)
    a = np.array(rows, dtype = np.int64)
    return a if kind == 'numpy' else B.asarray(a, dtype = 'int64')


PROMPT_KINDS = ['list', 'numpy', 'backend']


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
    return loss, grads


# ------------------------------------------------------------------ AC-04 data and training

def count_data(n, seed, length = SEQ):
    """ (x, y) int64 (n, length): sequences of cyclic counting from a random start and the same sequences shifted by one token """
    start = np.random.RandomState(seed).randint(0, VOCAB, n)
    seq   = (start[:, None] + np.arange(length + 1)[None, :]) % VOCAB
    return seq[:, :-1].astype(np.int64), seq[:, 1:].astype(np.int64)


def task_model(positional = 'learned', lr = LR, seed = MODEL_SEED):
    model = gpt_class()(VOCAB, SEQ, EMB, BLOCKS, HEADS, positional = positional)
    model.compile(optimizer = optimizer(lr))
    seed_task(model, seed)
    return model


def train_task(model, epochs = EPOCHS):
    """ train_on_batch over fixed shuffles of the training set; returns the mean batch loss of each epoch """
    x, y   = count_data(TRAIN_N, TRAIN_SEED)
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
