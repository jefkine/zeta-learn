# -*- coding: utf-8 -*-
"""Shared helpers of the FEAT-011 acceptance tests. Only the public interface of the library and of the example is used. Expected values
come from the spec: closed formulas computed here with numpy (the forward y = x @ E^T and the gradient of the shared matrix as the sum of
its two uses), the layers of spec section 4 assembled by hand in a plain Sequential, stored values taken from commit c42e7ff
(gen_stored.py), and plain-Python references. numpy is used here to build inputs and to compare (allowed in tests); torch is imported lazily.
The settings of the AC-09 task are the named constants below. Nothing in this file imports ztlearn at module level, so gen_stored.py can
import it under the library of c42e7ff."""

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

COMMIT   = 'c42e7ff'
BACKENDS = ['numpy', 'torch']
CONFIGS    = [('numpy', 'manual'), ('numpy', 'auto'), ('torch', 'manual'), ('torch', 'auto')]
CONFIG_IDS = ['-'.join(c) for c in CONFIGS]
POSITIONALS    = ['learned', 'sinusoidal']
NORMALIZATIONS = ['layer', 'rms']
FEAT007_ARGS   = ['vocab_size', 'max_length', 'embedding_dim', 'num_layers', 'num_heads', 'units', 'activation', 'dropout',
                  'normalization', 'positional', 'init_method', 'model_name', 'layer_prefix']
GPT_ARGS_15    = FEAT007_ARGS + ['num_experts', 'expert_top_k']

# ------------------------------------------------------------------ sizes
SPEC  = dict(vocab_size = 10, max_length = 8, embedding_dim = 16, num_layers = 2, num_heads = 4)      # the models of spec section 5
EQ    = dict(vocab_size = 7, max_length = 5, embedding_dim = 8, num_layers = 2, num_heads = 2, units = 8)   # numerical tests
FD_STEP = 1e-6

# the small shared-matrix models of AC-03 / AC-04: vocabulary V, width D, sequence length T, batch N
V, D, T, N = 7, 4, 5, 3

# ------------------------------------------------------------------ AC-09: the task
# cyclic counting from a random start, x[t] = (start + t) mod VOCAB, y[t] = x[t + 1]. Model: GPT(VOCAB, SEQ, EMB, BLOCKS, HEADS,
# units = HIDDEN, tie_weights = True), loss 'sparse_categorical_crossentropy', adam, float64, weights from seed_task.
VOCAB, SEQ, EMB, HEADS, BLOCKS = 10, 8, 16, 2, 1
HIDDEN                         = 16
TRAIN_N, EVAL_N                = 128, 128
TRAIN_SEED, EVAL_SEED          = 71, 72
EPOCHS, BATCH, LR              = 12, 32, 0.02   # calibrated with a throw-away TiedDense of the spec: the loss of epoch 12 is 0.007 times that of epoch 1, accuracy 1.0, a fraction of a second on numpy
MODEL_SEED, SHUFFLE_SEED       = 41, 5
EMBEDDING_SCALE                = 0.5    # standard deviation of the seeded token table
LOSS_FACTOR                    = 0.25   # mean loss of the last epoch is at most this times the mean loss of the first epoch
ACCURACY_MIN                   = 0.9    # held-out next-token accuracy and share of right greedy tokens
PROMPT_LEN, NEW_TOKENS         = 3, 10  # greedy continuation of held-out prompts (more new tokens than SEQ: the window slides)

# ------------------------------------------------------------------ the example
EXAMPLE_DIR  = os.path.join(ROOT, 'examples', 'text', 'shakespeare')
EXAMPLE      = os.path.join(EXAMPLE_DIR, 'shakespeare_gpt.py')
TEXT_DIR     = os.path.join(ROOT, 'ztlearn', 'datasets', 'text')
SHORT_TEXT   = 'tinyshakespeare_short.txt'
BIG_TEXT     = 'tinyshakespeare.txt'
DEFAULTS = dict(text = BIG_TEXT, chars = 200000, length = 64, step = 8, embedding = 64, layers = 2, heads = 4, dropout = 0.0, epochs = 5,
                batch_size = 32, lr = 0.003, validation = 0.1, prompt = 'ROMEO:', generate = 300, temperature = 0.8, top_k = 20, seed = 1)
# the SMALL options of FEAT-008 (seconds)
SMALL = dict(text = SHORT_TEXT, chars = 3000, length = 16, step = 8, embedding = 16, layers = 1, heads = 2, epochs = 2,
             batch_size = 16, generate = 50, prompt = 'First', seed = 1)
MOE_OPTS    = dict(experts = 3, expert_top_k = 2)
THREAD_ENV  = {'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4'}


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


def assert_close(got, ref, atol, label = ''):
    g, r = to_np(got), np.asarray(ref)
    assert g.shape == r.shape, '{} shape {} != {}'.format(label, g.shape, r.shape)
    assert np.all(np.isfinite(g)), '{} has non-finite values'.format(label)
    assert np.allclose(g.astype(np.float64), r.astype(np.float64), rtol = 0.0, atol = atol), \
        '{} max abs diff {:.3g}'.format(label, float(np.max(np.abs(g.astype(np.float64) - r.astype(np.float64)))) if g.size else 0.0)


# ------------------------------------------------------------------ classes and models

def layers_module():
    from ztlearn.dl import layers
    return layers


def tied_class():
    from ztlearn.dl.layers import TiedDense
    return TiedDense


def gpt_class():
    from ztlearn.dl.models import GPT
    return GPT


def make_gpt(base = None, **kwargs):
    """ GPT with the sizes of `base` (default SPEC), overridden by kwargs """
    sizes = dict(base if base is not None else SPEC)
    sizes.update(kwargs)
    return gpt_class()(**sizes)


def by_hand(vocab_size, max_length, embedding_dim, num_layers, num_heads, units = None, activation = 'gelu', dropout = 0.0,
            normalization = 'layer', positional = 'learned', init_method = 'glorot_uniform', layer_prefix = '', num_experts = None,
            expert_top_k = None, tie = True):
    """ the layers of spec section 4 added by hand to a plain Sequential, in the order of the GPT table; the last layer is
    TiedDense(<the embedding>) for tie = True and Dense(vocab_size) for tie = False """
    from ztlearn.dl.layers import Embedding, PositionalEmbedding, PositionalEncoding, Dropout, TransformerBlock, MixtureOfExperts
    from ztlearn.dl.layers import LayerNormalization, RMSNorm, Dense, TiedDense
    from ztlearn.dl.models import Sequential
    model = Sequential(init_method = init_method, layer_prefix = layer_prefix)
    embedding = Embedding(vocab_size, embedding_dim, input_length = max_length)
    model.add(embedding)
    model.add(PositionalEmbedding(max_length) if positional == 'learned' else PositionalEncoding())
    if dropout > 0:
        model.add(Dropout(dropout))
    for _ in range(num_layers):
        if num_experts is None:
            model.add(TransformerBlock(num_heads, units, activation, dropout, causal = True, normalization = normalization))
        else:
            experts = MixtureOfExperts(num_experts, top_k = expert_top_k, units = units, activation = activation)
            model.add(TransformerBlock(num_heads, dropout = dropout, causal = True, normalization = normalization, feed_forward = experts))
    model.add(LayerNormalization() if normalization == 'layer' else RMSNorm())
    model.add(TiedDense(embedding) if tie else Dense(vocab_size))
    return model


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


def copy_by_position(source, target):
    """ target's parameters get source's values by position in parameters(); names and shapes must correspond (here: be identical) """
    from ztlearn import backend as B
    ps, pt = source.parameters(), target.parameters()
    assert [p.name for p in ps] == [p.name for p in pt], ([p.name for p in ps], [p.name for p in pt])
    for a, b in zip(ps, pt):
        assert tuple(a.value.shape) == tuple(b.value.shape), (a.name, a.value.shape, b.value.shape)
        b.value[...] = B.asarray(to_np(a.value), dtype = B.dtype(b.value))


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


# ------------------------------------------------------------------ expected names and sizes (spec section 4)

def expected_names(num_layers, num_experts = None, positional = 'learned', normalization = 'layer', prefix = '', tie = False):
    """ the sorted parameter names of a GPT: with tie there is no dense_1 (the output matrix is embedding_1/weights) """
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


def expected_count(vocab, length, dim, layers, heads, units, experts = None, positional = 'learned', normalization = 'layer', tie = False):
    """ the number of scalar weights, from the sizes alone (experts None: plain feed-forward blocks) """
    hidden = units if units is not None else 4 * dim
    ff     = dim * hidden + hidden + hidden * dim + dim
    norm   = 2 * dim if normalization == 'layer' else dim
    attn   = 4 * (dim * dim + dim)
    gate   = 0 if experts is None else dim * experts + experts
    nets   = 1 if experts is None else experts
    block  = 2 * norm + attn + gate + nets * ff
    total  = vocab * dim + (length * dim if positional == 'learned' else 0) + layers * block + norm
    return total if tie else total + dim * vocab + vocab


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


# ------------------------------------------------------------------ the small shared-matrix models (AC-02, AC-03, AC-04, AC-05)

def small_tokens(n = N, t = T):
    """ a closed formula with repeated tokens in a row and in the batch, and tokens 5 and 6 of the vocabulary that never occur """
    return np.array([[(2 * i + j * j + 1) % 5 for j in range(t)] for i in range(n)], dtype = np.int64)


def small_gradient(n = N, t = T, v = V, offset = 0):
    """ a closed formula for an incoming gradient (n, t, v) """
    return np.array([[[math.sin(0.7 * (i + 1) + 0.37 * j + 0.11 * k + offset) for k in range(v)] for j in range(t)] for i in range(n)])


def small_labels(n = N, t = T, v = V):
    return np.array([[(3 * i + 2 * j + 1) % v for j in range(t)] for i in range(n)], dtype = np.int64)


def build_embedding(v = V, d = D, t = T):
    """ a built, formula-set Embedding named embedding_1 (as the first layer of a model) """
    from ztlearn.dl.layers import Embedding
    from ztlearn.dl.models import Sequential
    model = Sequential()
    emb   = Embedding(v, d, input_length = t)
    model.add(emb)
    set_formula(model)
    return model, emb


def build_model(kind, v = V, d = D, t = T):
    """ kind 'plain': Embedding, TiedDense. 'between': Embedding, Dense(d, tanh), (Activation), TiedDense. 'two': Embedding, TiedDense,
    Dense(d), TiedDense (two TiedDense layers on one Embedding). Weights are set from the formulas. Returns (model, embedding) """
    from ztlearn.dl.layers import Embedding, Dense, TiedDense
    from ztlearn.dl.models import Sequential
    model = Sequential()
    emb   = Embedding(v, d, input_length = t)
    model.add(emb)
    if kind == 'plain':
        model.add(TiedDense(emb))
    elif kind == 'between':
        model.add(Dense(d, activation = 'tanh'))
        model.add(TiedDense(emb))
    elif kind == 'two':
        model.add(TiedDense(emb))
        model.add(Dense(d))
        model.add(TiedDense(emb))
    else:
        raise ValueError(kind)
    set_formula(model)
    return model, emb


def manual_pass(model, x, g):
    """ forward (training) and the hand-written backward of every layer in reverse order, with the incoming gradient g (numpy): returns
    (output, gradient of the first layer's input) """
    signal = x
    for layer in model.layers:
        signal = layer.forward(signal, True)
    out  = to_np(signal)
    grad = arr(g)
    for layer in reversed(model.layers):
        grad = layer.backward(grad)
    return out, grad


def scatter_rows(tokens, rows, v):
    """ out[v] = the sum of rows[i] over the positions i with tokens[i] == v: the gradient of an embedding lookup (plain loops) """
    out = np.zeros((v, rows.shape[-1]))
    flat_t, flat_r = tokens.reshape(-1), rows.reshape(-1, rows.shape[-1])
    for i in range(flat_t.shape[0]):
        out[flat_t[i]] += flat_r[i]
    return out


# ------------------------------------------------------------------ AC-09 data and training

def count_data(n, seed, length = SEQ):
    start = np.random.RandomState(seed).randint(0, VOCAB, n)
    seq   = (start[:, None] + np.arange(length + 1)[None, :]) % VOCAB
    return seq[:, :-1].astype(np.int64), seq[:, 1:].astype(np.int64)


def task_model(lr = LR, seed = MODEL_SEED, **kwargs):
    args = dict(units = HIDDEN, tie_weights = True)
    args.update(kwargs)
    model = gpt_class()(VOCAB, SEQ, EMB, BLOCKS, HEADS, **args)
    model.compile(optimizer = optimizer(lr))
    seed_task(model, seed)
    return model


def train_task(model, epochs = EPOCHS):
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


def first_epoch_by_hand(opts, tie_weights = None, experts = None, expert_top_k = None, backend_name = 'numpy', mode = 'manual'):
    """ the steps of the example (FEAT-008 section 4), done here with the public API on the given backend; returns (train loss/token,
    valid loss/token, parameter count, vocabulary size). With tie_weights None the GPT call has no such argument (the model as before
    this task); with experts None it has no expert arguments """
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
    if tie_weights is not None:
        extra.update(tie_weights = tie_weights)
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
