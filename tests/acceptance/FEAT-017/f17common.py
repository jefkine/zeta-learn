# -*- coding: utf-8 -*-
"""Shared helpers of the FEAT-017 acceptance tests. Expected values come from the spec (docs/specifications/FEAT-017.md) and from data stored from
commit ca25cee (gen_stored.py: it runs scenario.py against a `git archive` of ca25cee, never against the working tree). Nothing here imports
ztlearn: the library is used only in the subprocesses that scenario.py runs in, so gen_stored.py can run it under the library of ca25cee.
Nothing needs git at test time."""

import difflib
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))

COMMIT   = 'ca25cee'
SCENARIO = os.path.join(HERE, 'scenario.py')
MARKER   = '@@RESULT@@'

CONFIGS    = [('numpy', 'manual'), ('numpy', 'auto'), ('torch', 'manual'), ('torch', 'auto')]
CONFIG_IDS = ['-'.join(c) for c in CONFIGS]
THREAD_ENV = {'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4'}

SEQ2SEQ_DIR = os.path.join(ROOT, 'examples', 'text', 'seq2seq')
SEQ2SEQ     = os.path.join(SEQ2SEQ_DIR, 'seq2seq_transformer.py')
SHAKES_DIR  = os.path.join(ROOT, 'examples', 'text', 'shakespeare')
SHAKES      = os.path.join(SHAKES_DIR, 'shakespeare_gpt.py')
TEXT_DIR    = os.path.join(ROOT, 'ztlearn', 'datasets', 'text')

# the files that section 7 of the spec lets this task change under ztlearn/ and examples/
SECTION_7_FILES = ['ztlearn/dl/models/trainer.py', 'ztlearn/utils/time_deco_utils.py', 'ztlearn/__init__.py',
                   'examples/text/seq2seq/seq2seq_transformer.py', 'examples/text/shakespeare/shakespeare_gpt.py']

# the words that the logging of fit and evaluate prints today
NOISE = ['START:', 'FINISH:', 'TIMER:', 'Computing']


def stored(name):
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)


def sha(data):
    if isinstance(data, str):
        data = data.encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def read(relative):
    with open(os.path.join(ROOT, relative), encoding = 'utf-8') as f:
        return f.read()


def run(cmd, timeout = 900, extra_env = None, cwd = None, root = None, drop_env = ('ZTLEARN_BACKEND', 'ZTLEARN_DIFF', 'PYTHONHASHSEED')):
    """ a subprocess whose Python imports the ztlearn of `root` (the repository root by default) """
    env = {k: v for k, v in os.environ.items() if k not in drop_env}
    env['PYTHONPATH'] = os.pathsep.join([root or ROOT, env.get('PYTHONPATH', '')])
    env['MPLBACKEND'] = 'Agg'
    env.update(extra_env or {})
    return subprocess.run(cmd, capture_output = True, env = env, cwd = cwd or root or ROOT, timeout = timeout)


def text_of(proc):
    """ (returncode, stdout, stderr) decoded as UTF-8 without any newline translation, so that a carriage return of a progress bar is seen """
    return proc.returncode, proc.stdout.decode('utf-8', errors = 'replace'), proc.stderr.decode('utf-8', errors = 'replace')


def pytest_cmd(targets, extra = ()):
    return [sys.executable, '-m', 'pytest'] + list(targets) + ['-q', '-p', 'no:cacheprovider'] + list(extra)


def config_env(backend, mode):
    env = dict(THREAD_ENV)
    if backend != 'numpy':
        env['ZTLEARN_BACKEND'] = backend
    if mode != 'manual':
        env['ZTLEARN_DIFF'] = mode
    return env


# ------------------------------------------------------------------ the scenarios of scenario.py

def scenario(args, backend = 'numpy', mode = 'manual', root = None, timeout = 600):
    """ run `scenario.py <args>` and return (output, result): the text the scenario wrote before the marker line, and the JSON after it """
    proc = run([sys.executable, SCENARIO] + list(args), timeout = timeout, extra_env = config_env(backend, mode), root = root)
    code, out, err = text_of(proc)
    assert code == 0, 'scenario {} failed with exit {}\nSTDOUT:\n{}\nSTDERR:\n{}'.format(args, code, out[-1500:], err[-2500:])
    assert MARKER in out, out[-800:]
    head, _, tail = out.rpartition(MARKER)
    return head, json.loads(tail)


# ------------------------------------------------------------------ placeholders for the time stamps and the durations of LogIfBusy

STAMP    = re.compile(r'(START|FINISH): [A-Z][a-z]{2}, \d{2} [A-Z][a-z]{2} \d{4} \d{2}:\d{2}:\d{2}')
DURATION = re.compile(r'(TIMER: .*? operation took: )(?:\d+ days?, )?\d+:\d{2}:\d{2}( \(h:mm:ss\) to complete\.)')


def normalize(text):
    """ the output with every time stamp and every duration replaced by a placeholder; nothing else is changed (blank lines and carriage returns stay) """
    text = STAMP.sub(r'\1: <TIME>', text)
    return DURATION.sub(r'\1<DURATION>\2', text)


# ------------------------------------------------------------------ the lines of the examples

SEQ2SEQ_EPOCH = re.compile(r'^epoch (\d+)/(\d+): train loss/token (\d+\.\d+) \| valid loss/token (\d+\.\d+) \| valid exact match (\d+\.\d+)$')
SHAKES_RUN    = re.compile(r'^shakespeare gpt: chars=(\d+) vocab=(\d+) train_windows=(\d+) valid_windows=(\d+) parameters=(\d+)$')
SHAKES_EPOCH  = re.compile(r'^epoch (\d+)/(\d+): train loss/token (\d+\.\d{4}) \| valid loss/token (\d+\.\d{4}) \| valid perplexity (\d+\.\d{2})$')
SHAKES_BLOCK  = re.compile(r'^--- generated ---\n(.*)\n--- end ---$', re.S | re.M)


def line_diff(old_digests, new_text):
    """ the opcodes (other than equal) of the line diff of `new_text` against the stored per-line digests: [(tag, old_first, old_last, [new lines])]
    with 1-based inclusive old line numbers (old_last < old_first for an insertion) """
    new_lines   = new_text.split('\n')
    new_digests = [sha(l) for l in new_lines]
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old_digests, new_digests, autojunk = False).get_opcodes():
        if tag != 'equal':
            out.append((tag, i1 + 1, i2, new_lines[j1:j2]))
    return out
