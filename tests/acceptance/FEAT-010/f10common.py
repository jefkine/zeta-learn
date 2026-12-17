# -*- coding: utf-8 -*-
"""Shared helpers of the FEAT-010 acceptance tests. Only the public interface of the library and of the example is used. Expected values
come from the spec: the layers of section 4 assembled by hand in a plain Sequential (the layers are pinned by FEAT-006 and FEAT-009), stored
values taken from commit f30bf15 (gen_stored.py), closed formulas, and plain-Python references. numpy is used here to build inputs and to
compare (allowed in tests); torch is imported lazily. The settings of the AC-06 task are the named constants below."""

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

COMMIT   = 'f30bf15'
BACKENDS = ['numpy', 'torch']
CONFIGS    = [('numpy', 'manual'), ('numpy', 'auto'), ('torch', 'manual'), ('torch', 'auto')]
CONFIG_IDS = ['-'.join(c) for c in CONFIGS]
POSITIONALS    = ['learned', 'sinusoidal']
NORMALIZATIONS = ['layer', 'rms']
FEAT007_ARGS   = ['vocab_size', 'max_length', 'embedding_dim', 'num_layers', 'num_heads', 'units', 'activation', 'dropout',
                  'normalization', 'positional', 'init_method', 'model_name', 'layer_prefix']

# ------------------------------------------------------------------ sizes
SPEC  = dict(vocab_size = 10, max_length = 8, embedding_dim = 16, num_layers = 2, num_heads = 4)      # the models of spec section 5
EQ    = dict(vocab_size = 7, max_length = 5, embedding_dim = 8, num_layers = 2, num_heads = 2, units = 8)   # numerical tests
EXPERTS_EQ = 4                                                                                          # experts of the numerical tests
GAP_MIN = 5e-3    # AC-05: the smallest distance between the k-th and the (k+1)-th gate score a finite-difference point may have
FD_STEP = 1e-6

# ------------------------------------------------------------------ AC-06: the task (calibrated with a hand-assembled Sequential of the same layers)
# cyclic counting from a random start, x[t] = (start + t) mod VOCAB, y[t] = x[t + 1]. Model: GPT(VOCAB, SEQ, EMB, BLOCKS, HEADS,
# units = HIDDEN, num_experts = TASK_EXPERTS, expert_top_k = TASK_TOP_K), loss 'sparse_categorical_crossentropy', adam, float64.
VOCAB, SEQ, EMB, HEADS, BLOCKS = 10, 8, 16, 2, 1
HIDDEN, TASK_EXPERTS, TASK_TOP_K = 16, 3, 2
TRAIN_N, EVAL_N                = 128, 128
TRAIN_SEED, EVAL_SEED          = 71, 72
EPOCHS, BATCH, LR              = 8, 32, 0.01
MODEL_SEED, SHUFFLE_SEED       = 41, 5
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


def make_gpt(base = None, **kwargs):
    """ GPT with the sizes of `base` (default SPEC), overridden by kwargs """
    sizes = dict(base if base is not None else SPEC)
    sizes.update(kwargs)
    return gpt_class()(**sizes)


def by_hand(vocab_size, max_length, embedding_dim, num_layers, num_heads, units = None, activation = 'gelu', dropout = 0.0,
            normalization = 'layer', positional = 'learned', init_method = 'glorot_uniform', layer_prefix = '', num_experts = 1, expert_top_k = None):
    """ the layers of spec section 4 for num_experts = E, added by hand to a plain Sequential, in the order of the table """
    from ztlearn.dl.layers import Embedding, PositionalEmbedding, PositionalEncoding, Dropout, TransformerBlock, MixtureOfExperts
    from ztlearn.dl.layers import LayerNormalization, RMSNorm, Dense
    from ztlearn.dl.models import Sequential
    model = Sequential(init_method = init_method, layer_prefix = layer_prefix)
    model.add(Embedding(vocab_size, embedding_dim, input_length = max_length))
    model.add(PositionalEmbedding(max_length) if positional == 'learned' else PositionalEncoding())
    if dropout > 0:
        model.add(Dropout(dropout))
    for _ in range(num_layers):
        model.add(TransformerBlock(num_heads, dropout = dropout, causal = True, normalization = normalization,
                                   feed_forward = MixtureOfExperts(num_experts, top_k = expert_top_k, units = units, activation = activation)))
    model.add(LayerNormalization() if normalization == 'layer' else RMSNorm())
    model.add(Dense(vocab_size))
    return model


def moe_layers(model):
    """ the feed_forward sublayer of every TransformerBlock of the model, in order """
    out = []
    for layer in model.layers:
        if type(layer).__name__ == 'TransformerBlock':
            found = [s for s in layer.sublayers() if s.name.endswith('/feed_forward')]
            assert len(found) == 1, [s.name for s in layer.sublayers()]
            out.append(found[0])
    return out


def sub(layer, short):
    found = [s for s in layer.sublayers() if s.name.endswith('/' + short)]
    assert len(found) == 1, (short, [s.name for s in layer.sublayers()])
    return found[0]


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
    """ training-friendly values keyed by name: gains ones, shifts and biases zeros, the token and position tables standard normal, other
    weights Glorot uniform """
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


def optimizer(lr = 0.01, name = 'adam'):
    from ztlearn.optimizers import register_opt
    return register_opt(optimizer_name = name, lr = lr)


def tokens_np(n, t, vocab, seed = 3):
    return np.random.RandomState(seed).randint(0, vocab, (n, t)).astype(np.int64)


def parameter_count(model):
    from ztlearn import backend as B
    return sum(int(B.size(p.value)) for p in model.parameters())


# ------------------------------------------------------------------ expected names and sizes (spec section 4)

def expected_names(num_layers, num_experts, positional = 'learned', normalization = 'layer', prefix = '', dropout = False):
    names = [prefix + 'embedding_1/weights']
    if positional == 'learned':
        names.append(prefix + 'positionalembedding_1/weights')
    norm = ['gamma', 'beta'] if normalization == 'layer' else ['gamma']
    for b in range(1, num_layers + 1):
        base = '{}transformerblock_{}/'.format(prefix, b)
        names += [base + 'norm_1/' + n for n in norm] + [base + 'norm_2/' + n for n in norm]
        names += [base + 'attention/{}/{}'.format(q, w) for q in ('query', 'key', 'value', 'output') for w in ('weights', 'bias')]
        names += [base + 'feed_forward/gate/weights', base + 'feed_forward/gate/bias']
        for e in range(num_experts):
            names += [base + 'feed_forward/expert_{}/{}/{}'.format(e, l, w) for l in ('hidden', 'output') for w in ('weights', 'bias')]
    if normalization == 'layer':
        names += [prefix + 'layernormalization_1/gamma', prefix + 'layernormalization_1/beta']
    else:
        names.append(prefix + 'rmsnorm_1/gamma')
    return sorted(names + [prefix + 'dense_1/weights', prefix + 'dense_1/bias'])


def expected_count(vocab, length, dim, layers, heads, units, experts, positional = 'learned', normalization = 'layer'):
    """ the number of scalar weights, from the sizes alone """
    hidden = units if units is not None else 4 * dim
    ff     = dim * hidden + hidden + hidden * dim + dim
    norm   = 2 * dim if normalization == 'layer' else dim
    attn   = 4 * (dim * dim + dim)
    gate   = dim * experts + experts
    block  = 2 * norm + attn + gate + experts * ff
    total  = vocab * dim + (length * dim if positional == 'learned' else 0) + layers * block + norm + dim * vocab + vocab
    return total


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


def gate_scores(model, x):
    """ the scores (N, T, E) that the gate of each block gives for the tokens x: the output of each block's public `gate` sublayer, read by
    wrapping its forward for one pass (the real output is returned unchanged) """
    records, gates = [], [sub(moe, 'gate') for moe in moe_layers(model)]
    originals      = [g.forward for g in gates]
    for g, orig in zip(gates, originals):
        def spy(inputs, training = False, _orig = orig):
            out = _orig(inputs, training)
            records.append(to_np(out))
            return out
        g.forward = spy
    try:
        model.forward(x, training = False)
    finally:
        for g, orig in zip(gates, originals):
            g.forward = orig
    assert len(records) == len(gates)
    return records


def min_gate_gap(model, x, k):
    """ the smallest, over blocks and positions, of (k-th largest gate score) - ((k+1)-th largest) """
    gaps = []
    for s in gate_scores(model, x):
        order = np.sort(s, axis = -1)[..., ::-1]
        gaps.append(float(np.min(order[..., k - 1] - order[..., k])))
    return min(gaps)


# ------------------------------------------------------------------ AC-06 data and training

def count_data(n, seed, length = SEQ):
    start = np.random.RandomState(seed).randint(0, VOCAB, n)
    seq   = (start[:, None] + np.arange(length + 1)[None, :]) % VOCAB
    return seq[:, :-1].astype(np.int64), seq[:, 1:].astype(np.int64)


def task_model(lr = LR, seed = MODEL_SEED, **kwargs):
    args = dict(units = HIDDEN, num_experts = TASK_EXPERTS, expert_top_k = TASK_TOP_K)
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


def first_epoch_by_hand(opts, experts = None, expert_top_k = None, backend_name = 'numpy', mode = 'manual'):
    """ the steps of the example (FEAT-008 section 4), done here with the public API on the given backend; returns (train loss/token,
    valid loss/token). With experts / expert_top_k None the GPT call has no such arguments (the model as before this task) """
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
        extra = dict(num_experts = experts, expert_top_k = expert_top_k)
    model = GPT(tok.vocab_size, o['length'], o['embedding'], o['layers'], o['heads'], dropout = o['dropout'], **extra)
    model.compile(optimizer = register_opt(optimizer_name = 'adam', lr = o['lr']))
    stats = model.fit(tx, ty, batch_size = o['batch_size'], epochs = 1, validation_data = (vx, vy))
    return float(stats['train_loss'][0]) / o['length'], float(stats['valid_loss'][0]) / o['length'], parameter_count(model), tok.vocab_size
