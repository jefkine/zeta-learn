"""Verifier tests of FEAT-015: the example as a subprocess, and GPT / DecoderBlock / tokenizer functions bit-identical to commit 5182212."""
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
PY = os.path.join(ROOT, '.venv', 'bin', 'python')
EXDIR = os.path.join(ROOT, 'examples', 'text', 'seq2seq')
SCRIPT = 'seq2seq_transformer.py'
SMALL = ['--samples', '200', '--digits', '3', '--embedding', '16', '--layers', '1', '--heads', '2', '--epochs', '2', '--batch-size', '32', '--show', '3']


def run(args, env_extra = None):
    env = dict(os.environ, MPLBACKEND = 'Agg', OMP_NUM_THREADS = '2', OPENBLAS_NUM_THREADS = '2')
    env.pop('ZTLEARN_BACKEND', None); env.pop('ZTLEARN_DIFF', None)
    env.update(env_extra or {})
    return subprocess.run([PY, SCRIPT] + args, cwd = EXDIR, env = env, capture_output = True, text = True, timeout = 500)


def snapshot(path):
    out = {}
    for d, _, fs in os.walk(path):
        if '__pycache__' in d:
            continue
        for f in fs:
            out[os.path.join(d, f)] = os.path.getmtime(os.path.join(d, f))
    return out


@pytest.mark.parametrize('task, backend, diff', [('sort', 'numpy', 'manual'), ('sort', 'numpy', 'auto'), ('sort', 'torch', 'manual'), ('sort', 'torch', 'auto'),
                                                 ('reverse', 'numpy', 'manual'), ('reverse', 'torch', 'auto'), ('add', 'numpy', 'manual'), ('add', 'torch', 'auto')])
def test_example_runs_each_task_each_config_and_writes_nothing(task, backend, diff):
    before = snapshot(EXDIR)
    cwd_files = set(os.listdir(EXDIR))
    r = run(SMALL + ['--task', task], dict(ZTLEARN_BACKEND = backend, ZTLEARN_DIFF = diff))
    assert r.returncode == 0, r.stderr[-1500:]
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    assert any(l.startswith('seq2seq transformer:') and 'task=' + task in l and 'parameters=' in l for l in lines)
    epochs = [l for l in lines if l.startswith('epoch ')]
    assert len(epochs) == 2
    for i, l in enumerate(epochs, 1):
        assert re.match(r'epoch %d/2: train loss/token [0-9.]+ \| valid loss/token [0-9.]+ \| valid exact match [0-9.]+$' % i, l), l
    assert len([l for l in lines if ' -> ' in l]) == 3
    assert snapshot(EXDIR) == before and set(os.listdir(EXDIR)) == cwd_files


def test_example_tasks_data_is_right_add():
    # --show with the add task prints a+b -> sum: verify arithmetic of the targets printed (model output may be wrong, target is in parens)
    r = run(SMALL + ['--task', 'add', '--epochs', '1', '--show', '10'])
    assert r.returncode == 0, r.stderr[-800:]
    shown = [l for l in r.stdout.splitlines() if ' -> ' in l]
    assert shown
    for l in shown:
        m = re.match(r'(\d+)\+(\d+) -> (\d+) \((\d+)\)$', l)
        assert m, l
        a, b, out, tgt = m.groups()
        assert len(a) == len(b) == 3 and len(out) == len(tgt) == 4
        assert int(a) + int(b) == int(tgt), l


def test_example_target_correct_sort_reverse():
    for task, f in (('sort', lambda s: ''.join(sorted(s))), ('reverse', lambda s: s[::-1])):
        r = run(SMALL + ['--task', task, '--epochs', '1', '--show', '10'])
        for l in r.stdout.splitlines():
            m = re.match(r'(\d+) -> (\d+) \((\d+)\)$', l)
            if m:
                assert f(m.group(1)) == m.group(3), (task, l)


@pytest.mark.parametrize('args', [
    ['--digits', '0'], ['--digits', '-1'], ['--embedding', '0'], ['--layers', '0'], ['--heads', '0'], ['--epochs', '0'], ['--batch-size', '0'],
    ['--samples', '9'], ['--show', '-1'], ['--embedding', '16', '--heads', '3'], ['--lr', '0'], ['--lr', '-1'], ['--lr', 'nan'], ['--lr', 'inf'],
])
def test_example_invalid_options_one_line_error_nonzero_nothing_trained(args):
    r = run(args)
    assert r.returncode != 0
    err = r.stderr.strip().splitlines()
    assert err and err[-1].startswith('error:') and len(err) == 1, r.stderr
    assert 'epoch ' not in r.stdout and 'Traceback' not in r.stderr


def test_example_argparse_errors_and_help():
    r = run(['--task', 'foo']); assert r.returncode != 0
    r = run(['--positional', 'rotary']); assert r.returncode != 0
    r = run(['--help']); assert r.returncode == 0
    for opt in ['--task', '--digits', '--samples', '--embedding', '--layers', '--heads', '--epochs', '--batch-size', '--lr', '--positional', '--show', '--seed']:
        assert opt in r.stdout
    assert 'many more epochs' in ' '.join(r.stdout.split())


def test_example_show_zero_and_sinusoidal_and_big_show():
    r = run(SMALL + ['--show', '0', '--positional', 'sinusoidal'])
    assert r.returncode == 0 and ' -> ' not in r.stdout
    r = run(SMALL + ['--show', '1000'])
    assert r.returncode == 0 and len([l for l in r.stdout.splitlines() if ' -> ' in l]) == 20


def test_example_imports():
    src = open(os.path.join(EXDIR, SCRIPT)).read()
    assert 'torch' not in src and 'get_backend' not in src


# ---------------------------------------------------------------- unchanged against 5182212

OLD = os.path.join(tempfile.gettempdir(), 'verif_feat015_old_tree')

PROBE = r'''
import sys, json, hashlib
import numpy as np
from ztlearn import backend as B
import ztlearn
B.set_floatx('float64'); B.seed(3)
from ztlearn.dl.models import GPT
from ztlearn.dl.layers import DecoderBlock
from ztlearn.utils import tokenizer as tk
from ztlearn.utils import CharTokenizer, next_token_pairs, perplexity
out = {}
out['file'] = ztlearn.__file__
g = GPT(11, 8, 10, 2, 2, num_experts = None) if False else GPT(11, 8, 10, 2, 2)
g.compile(optimizer = 'adam')
x = np.random.RandomState(1).randint(0, 11, (3, 6)); y = np.random.RandomState(2).randint(0, 11, (3, 6))
lg = B.to_numpy(g.forward(B.asarray(x, dtype = B.floatx()), False))
out['gpt_logits'] = hashlib.sha256(np.ascontiguousarray(lg).tobytes()).hexdigest()
from ztlearn.differentiation import get_engine
e = get_engine()
loss, _ = e.gradients(g, g.objective, B.asarray(x, dtype = B.floatx()), B.asarray(y, dtype = 'int64'))
out['gpt_loss'] = float(loss)
h = hashlib.sha256()
for p in g.parameters():
    h.update(np.ascontiguousarray(B.to_numpy(p.grad)).tobytes())
out['gpt_grads'] = h.hexdigest()
e.release(g)
for p in g.parameters(): p.grad = None
B.seed(4)
out['gen'] = g.generate(x[0, :3], 5, temperature = 0.8, top_k = 4).tolist()
d = DecoderBlock(2)
d.build([(5, 8), (4, 8)])
for p in d.parameters():
    p.value = B.asarray(np.random.RandomState(abs(hash(p.name.split('/', 1)[-1])) % 1000 if False else (sum(map(ord, p.name.split('/', 1)[-1])) % 1000)).uniform(-0.5, 0.5, tuple(B.shape(p.value))), dtype = B.floatx())
a = B.asarray(np.random.RandomState(5).normal(size = (2, 5, 8)), dtype = B.floatx()); c = B.asarray(np.random.RandomState(6).normal(size = (2, 4, 8)), dtype = B.floatx())
o = d.forward([a, c], True)
gr = d.backward(B.asarray(np.random.RandomState(7).normal(size = (2, 5, 8)), dtype = B.floatx()))
hh = hashlib.sha256()
for arr_ in [o] + list(gr) + [p.grad for p in d.parameters()]:
    hh.update(np.ascontiguousarray(B.to_numpy(arr_)).tobytes())
out['decoder'] = hh.hexdigest()
t = CharTokenizer('hello world')
out['tok'] = [t.vocab_size, t.encode('hello'), t.decode(t.encode('low'))]
xs, ys = next_token_pairs(list(range(20)), 4, 2)
out['pairs'] = [xs.tolist(), ys.tolist()]
out['ppl'] = perplexity(1.5, 3)
out['tk_all'] = sorted(n for n in dir(tk) if not n.startswith('_'))
out['bk'] = [sorted(B.__all__) if hasattr(B, '__all__') else None]
print(json.dumps(out))
'''


def probe(root):
    env = dict(os.environ, PYTHONPATH = root, OMP_NUM_THREADS = '2')
    env.pop('ZTLEARN_BACKEND', None); env.pop('ZTLEARN_DIFF', None)
    r = subprocess.run([PY, '-I', '-c', 'import sys; sys.path.insert(0, %r)\n' % root + PROBE], cwd = tempfile.gettempdir(), env = env, capture_output = True, text = True, timeout = 300)
    assert r.returncode == 0, r.stderr[-2000:]
    import json
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_gpt_decoder_tokenizer_bit_identical_to_5182212():
    if not os.path.isdir(OLD):
        os.makedirs(OLD)
        arc = subprocess.run('git archive 5182212 ztlearn | tar -x -C %s' % OLD, shell = True, cwd = ROOT, capture_output = True, text = True)
        if arc.returncode != 0:
            pytest.fail('git archive refused/failed: ' + arc.stderr)
    new = probe(ROOT)
    old = probe(OLD)
    assert old['file'].startswith(OLD) and new['file'].startswith(ROOT), (old['file'], new['file'])
    for k in ('gpt_logits', 'gpt_loss', 'gpt_grads', 'gen', 'decoder', 'tok', 'pairs', 'ppl', 'bk'):
        assert old[k] == new[k], k
    assert set(new['tk_all']) - set(old['tk_all']) <= {'seq2seq_pairs', 'check_token_matrix'}
    assert set(old['tk_all']) <= set(new['tk_all'])


def test_files_listed_unchanged_have_no_diff():
    # trainer.py was in this list; FEAT-017 changed it on purpose (the log argument), so it was taken out with the human's approval (2026-12-19).
    # gpt.py (one token-choice implementation) and multihead.py, cross.py, block.py, decoder.py (padding masks) were changed on purpose by later
    # tasks and were taken out the same way (2026-12-19); of the attention folder attention.py, functions.py and __init__.py stay listed
    r = subprocess.run(['git', 'diff', '--stat', '5182212', '--', 'ztlearn/backend', 'ztlearn/autodiff', 'ztlearn/differentiation',
                        'ztlearn/dl/models/decisions.py', 'ztlearn/dl/models/sequential.py', 'ztlearn/dl/layers/attention/attention.py',
                        'ztlearn/dl/layers/attention/functions.py', 'ztlearn/dl/layers/attention/__init__.py',
                        'ztlearn/dl/layers/transformer/feedforward.py',
                        'ztlearn/dl/layers/transformer/mixture.py', 'ztlearn/dl/layers/transformer/positional.py', 'ztlearn/dl/layers/embedding.py',
                        'ztlearn/dl/layers/base.py', 'ztlearn/dl/layers/containers.py', 'ztlearn/dl/layers/core.py', 'ztlearn/dl/layers/normalization.py'],
                       cwd = ROOT, capture_output = True, text = True)
    assert r.stdout.strip() == '' and r.returncode == 0
