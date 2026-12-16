# -*- coding: utf-8 -*-
"""Shared helpers of the FEAT-008 acceptance tests. Only the public interface of the library and of the example is used. Expected values
come from the spec (section 4 formulas, plain-Python loops), never from running the implementation.

Interpretations (also listed in the report to the orchestrator):
  I-1  split: n_valid = int(len(tokens) * validation); the validation text is tokens[len(tokens) - n_valid:], the training text the rest.
       The option sets used here make int(), round() and ceil() agree, so the tests do not depend on that choice for the counts.
  I-2  windows: count = (len(text) - length - 1) // step + 1 (the formula of next_token_pairs), 0 when len(text) < length + 1.
  I-3  parameters: the total number of scalar weights of GPT(vocab, length, embedding, layers, heads, dropout = dropout).
  I-4  the generated block: the text between the line '--- generated ---' and the line '--- end ---'; the newline that ends the first
       line and the newline that precedes the second are not part of it.
  I-5  the example's output is captured as bytes and decoded as UTF-8 (no newline translation), so that a '\\r' in a progress bar or in
       the text is seen as written.
"""

import functools
import math
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))

EXAMPLE_DIR  = os.path.join(ROOT, 'examples', 'text', 'shakespeare')
EXAMPLE      = os.path.join(EXAMPLE_DIR, 'shakespeare_gpt.py')
TEXT_DIR     = os.path.join(ROOT, 'ztlearn', 'datasets', 'text')
SHORT_TEXT   = 'tinyshakespeare_short.txt'
BIG_TEXT     = 'tinyshakespeare.txt'

CONFIGS    = [('numpy', 'manual'), ('numpy', 'auto'), ('torch', 'manual'), ('torch', 'auto')]
CONFIG_IDS = ['-'.join(c) for c in CONFIGS]

# ------------------------------------------------------------------ the defaults of section 4
DEFAULTS = dict(text = BIG_TEXT, chars = 200000, length = 64, step = 8, embedding = 64, layers = 2, heads = 4, dropout = 0.0, epochs = 5,
                batch_size = 32, lr = 0.003, validation = 0.1, prompt = 'ROMEO:', generate = 300, temperature = 0.8, top_k = 20, seed = 1)

# ------------------------------------------------------------------ AC-04, AC-05, AC-07: a small, quick run (seconds)
# 3000 characters of the short text: 52 distinct characters, 300 validation tokens (int, round and ceil of 3000 * 0.1 agree).
SMALL = dict(text = SHORT_TEXT, chars = 3000, length = 16, step = 8, embedding = 16, layers = 1, heads = 2, epochs = 2,
             batch_size = 16, generate = 50, prompt = 'First', seed = 1)

# ------------------------------------------------------------------ AC-06: the learning setting (a correct implementation: a few seconds on numpy)
# 20000 characters of tinyshakespeare.txt, 1 block, 4 epochs. The bound is the unigram model of the training text (add-one smoothing over
# the vocabulary) evaluated on the targets of the validation windows; the validation loss per token of the last epoch must be below it.
AC06_OPTS        = dict(text = BIG_TEXT, chars = 20000, length = 32, step = 8, embedding = 32, layers = 1, heads = 2, epochs = 4,
                        batch_size = 32, lr = 0.003, generate = 20, prompt = 'First', seed = 1)
AC06_MAX_SECONDS = 60.0     # wall time of the whole subprocess

THREAD_ENV = {'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4'}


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


def run_raw(args, backend = 'numpy', mode = 'manual', timeout = 600):
    env = {k: v for k, v in os.environ.items() if k not in ('ZTLEARN_BACKEND', 'ZTLEARN_DIFF', 'PYTHONHASHSEED')}
    env['PYTHONPATH'] = os.pathsep.join([ROOT, env.get('PYTHONPATH', '')])
    env['MPLBACKEND'] = 'Agg'
    env.update(THREAD_ENV)
    if backend != 'numpy':
        env['ZTLEARN_BACKEND'] = backend
    if mode != 'manual':
        env['ZTLEARN_DIFF'] = mode
    start = time.time()
    proc  = subprocess.run([sys.executable, EXAMPLE] + list(args), capture_output = True, env = env, cwd = EXAMPLE_DIR, timeout = timeout)
    return Result(proc, time.time() - start)


@functools.lru_cache(maxsize = None)
def _cached(args, backend, mode):
    return run_raw(args, backend, mode)


def run_example(opts, backend = 'numpy', mode = 'manual', extra = (), fresh = False):
    """ run the example from its own directory; results are cached per (arguments, backend, mode) unless fresh """
    args = tuple(to_args(opts)) + tuple(extra)
    return run_raw(args, backend, mode) if fresh else _cached(args, backend, mode)


# ------------------------------------------------------------------ parsing the three kinds of line of section 4
RUN_RE   = re.compile(r'^shakespeare gpt: chars=(\d+) vocab=(\d+) train_windows=(\d+) valid_windows=(\d+) parameters=(\d+)$', re.M)
EPOCH_RE = re.compile(r'^epoch (\d+)/(\d+): train loss/token (\d+\.\d{4}) \| valid loss/token (\d+\.\d{4}) \| valid perplexity (\d+\.\d{2})$', re.M)
BLOCK_RE = re.compile(r'^--- generated ---\n(.*)\n--- end ---$', re.S | re.M)


def parse_run_line(out):
    found = RUN_RE.findall(out)
    assert len(found) == 1, 'expected exactly one run line, found {}'.format(len(found))
    return dict(zip(('chars', 'vocab', 'train_windows', 'valid_windows', 'parameters'), (int(v) for v in found[0])))


def parse_epoch_lines(out):
    """ list of (index, total, train loss/token, valid loss/token, valid perplexity) """
    return [(int(i), int(n), float(a), float(b), float(c)) for i, n, a, b, c in EPOCH_RE.findall(out)]


def epoch_line_strings(out):
    return [m.group(0) for m in EPOCH_RE.finditer(out)]


def parse_block(out):
    """ the generated text (I-4), or None when there is no block """
    assert out.count('--- generated ---') <= 1 and out.count('--- end ---') <= 1, 'more than one marker'
    m = BLOCK_RE.search(out)
    if m is None:
        assert '--- generated ---' not in out and '--- end ---' not in out, 'markers are not on lines of their own, in order'
    return None if m is None else m.group(1)


# ------------------------------------------------------------------ references from the spec
def read_text(name, chars):
    with open(os.path.join(TEXT_DIR, name), encoding = 'utf-8') as f:
        text = f.read()
    return text[:chars] if chars else text


def split_tokens(tokens, validation):
    n_valid = int(len(tokens) * validation)
    return tokens[:len(tokens) - n_valid], tokens[len(tokens) - n_valid:]


def window_count(n_tokens, length, step):
    return 0 if n_tokens < length + 1 else (n_tokens - length - 1) // step + 1


def windows(tokens, length, step):
    """ (x, y) as lists of lists, from the definition in the docstring of next_token_pairs """
    n = window_count(len(tokens), length, step)
    return ([tokens[i * step: i * step + length] for i in range(n)], [tokens[i * step + 1: i * step + length + 1] for i in range(n)])


def parameter_count(vocab, length, embedding, layers, heads, dropout = 0.0):
    from ztlearn import backend as B
    from ztlearn.dl.models import GPT
    model = GPT(vocab, length, embedding, layers, heads, dropout = dropout)
    return sum(int(B.size(p.value)) for p in model.parameters())


def expected_counts(opts):
    o      = merged(opts)
    text   = read_text(o['text'], o['chars'])
    vocab  = sorted(set(text))
    tokens = [vocab.index(c) for c in text]
    train, valid = split_tokens(tokens, o['validation'])
    return dict(chars = len(text), vocab = len(vocab),
                train_windows = window_count(len(train), o['length'], o['step']),
                valid_windows = window_count(len(valid), o['length'], o['length']),
                parameters    = parameter_count(len(vocab), o['length'], o['embedding'], o['layers'], o['heads'], o['dropout']))


def unigram_loss_per_token(train, targets, vocab_size):
    """ add-one smoothed unigram model of the training tokens, mean negative log-probability of the target tokens """
    counts = [1] * vocab_size
    for t in train:
        counts[t] += 1
    total = len(train) + vocab_size
    return -math.fsum(math.log(counts[t] / total) for t in targets) / len(targets)


def numpy_nll_per_token(logits, labels):
    """ mean over every token of -log softmax(logits)[label], plain Python in float64; logits: nested lists (N, T, V) """
    total, count = [], 0
    for row, lab in zip(logits, labels):
        for vec, y in zip(row, lab):
            m = max(vec)
            lse = m + math.log(math.fsum(math.exp(v - m) for v in vec))
            total.append(lse - vec[y])
            count += 1
    return math.fsum(total) / count
