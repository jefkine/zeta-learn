# -*- coding: utf-8 -*-
"""Shared helpers of the REFAC-011 acceptance tests, and the scenarios whose results are stored from commit 6b19be5 (gen_stored.py).
Only the public interface of the library is used. Nothing here imports ztlearn at module level, so that gen_stored.py can run the scenarios
against a `git archive` of 6b19be5. The weights of every model are set from a numpy generator keyed by the parameter name, so the same
values are used on both backends and at both commits."""

import json
import os
import subprocess
import sys
import zlib

import numpy as np

HERE   = os.path.dirname(os.path.abspath(__file__))
ROOT   = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
COMMIT = '6b19be5'

# ------------------------------------------------------------------ the cases (spec AC-01 / AC-02)

TEMPERATURES = [0, 0.5, 1, 2]
TOP_KS       = [None, 1, 3, 7, 50]          # the vocabulary has 7 tokens: 7 is the vocabulary size, 50 is above it
GPT_SIZES    = dict(vocab_size = 7, max_length = 6, embedding_dim = 8, num_layers = 1, num_heads = 2, units = 12)
GPT_MODELS   = {
    'learned'    : dict(positional = 'learned'),
    'sinusoidal' : dict(positional = 'sinusoidal', normalization = 'rms'),
    'rotary'     : dict(positional = 'rotary'),
    'experts'    : dict(positional = 'learned', num_experts = 3, expert_top_k = 2),
    'tied'       : dict(positional = 'learned', tie_weights = True),
}
TRANSLATE_SIZES  = dict(source_vocab = 6, target_vocab = 7, source_length = 4, target_length = 5, embedding_dim = 8, num_layers = 1, num_heads = 2)
TRANSLATE_MODELS = {'learned': dict(positional = 'learned'), 'sinusoidal': dict(positional = 'sinusoidal', normalization = 'rms')}


def seed_weights(model, seed = 7, scale = 0.7):
    from ztlearn import backend as B
    for p in model.parameters():
        rng = np.random.RandomState((seed * 7919 + zlib.crc32(p.name.encode())) % (2 ** 32))
        a   = rng.uniform(-scale, scale, tuple(p.value.shape))
        if p.name.endswith('gamma'):
            a = a + 1.0
        p.value[...] = B.asarray(a, dtype = B.dtype(p.value))


def setup(backend = 'numpy'):
    from ztlearn import backend as B
    B.set_backend(backend)
    B.set_floatx('float64')
    B.set_differentiation('manual')
    return B


def next_draw(B):
    return B.to_numpy(B.uniform(0.0, 1.0, (4,), dtype = 'float64')).tolist()


def prompts(batch):
    rows = [[1, 2, 3], [4, 0, 5], [6, 6, 1]]
    return rows[:batch]


def gpt_calls(name):
    """ the (batch, max_new_tokens, temperature, top_k, use_cache) calls of one GPT model: the full grid on batch 3 without the cache, a few with the
    cache and with a batch of 1; the generation runs past max_length (6) so that the window slides in some calls """
    calls = [(3, 5, t, k, False) for t in TEMPERATURES for k in TOP_KS]
    calls += [(1, 7, t, k, False) for t in (0.5, 2) for k in (None, 3)]
    calls += [(3, 2, t, k, True) for t in (0, 1) for k in (None, 3, 50)]
    return calls


def run_gpt(name, backend):
    from ztlearn.dl.models import GPT
    B = setup(backend)
    out = {}
    model = GPT(**dict(GPT_SIZES, **GPT_MODELS[name]))
    seed_weights(model)
    for i, (batch, new, temperature, top_k, cache) in enumerate(gpt_calls(name)):
        B.seed(100 + i)
        tokens = model.generate(prompts(batch), new, temperature = temperature, top_k = top_k, use_cache = cache)
        out['{}|{}|{}|{}|{}|{}'.format(i, batch, new, temperature, top_k, cache)] = {'tokens': np.asarray(tokens).tolist(), 'draw': next_draw(B)}
    return out


def translate_calls():
    calls = [(3, None, t, k) for t in TEMPERATURES for k in TOP_KS]
    calls += [(1, 3, t, k) for t in (0.5, 2) for k in (None, 3)]
    return calls


def run_translate(name, backend):
    from ztlearn.dl.models import Transformer
    B = setup(backend)
    out = {}
    model = Transformer(**dict(TRANSLATE_SIZES, **TRANSLATE_MODELS[name]))
    seed_weights(model)
    source = np.random.RandomState(5).randint(0, TRANSLATE_SIZES['source_vocab'], (3, TRANSLATE_SIZES['source_length']))
    for i, (batch, new, temperature, top_k) in enumerate(translate_calls()):
        B.seed(200 + i)
        tokens = model.translate(source[:batch], 2, max_new_tokens = new, temperature = temperature, top_k = top_k)
        out['{}|{}|{}|{}|{}'.format(i, batch, new, temperature, top_k)] = {'tokens': np.asarray(tokens).tolist(), 'draw': next_draw(B)}
    return out


def scenario(backend, root = None):
    """ every stored case, as one dict; with `root` the code of that folder is used (a fresh interpreter, PYTHONPATH = root) """
    if root is None:
        return {'gpt': {n: run_gpt(n, backend) for n in GPT_MODELS}, 'translate': {n: run_translate(n, backend) for n in TRANSLATE_MODELS}}
    env = {k: v for k, v in os.environ.items() if k not in ('ZTLEARN_BACKEND', 'ZTLEARN_DIFF')}
    env['PYTHONPATH'] = root
    proc = subprocess.run([sys.executable, '-I', os.path.join(HERE, 'r11common.py'), backend], cwd = root, env = dict(env, PYTHONPATH = root),
                          capture_output = True, text = True, check = True)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def stored(name):
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)


def read(path):
    with open(os.path.join(ROOT, path), encoding = 'utf-8') as f:
        return f.read()


if __name__ == '__main__':
    sys.path.insert(0, os.getcwd())
    print(json.dumps(scenario(sys.argv[1])))
