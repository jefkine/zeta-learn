# -*- coding: utf-8 -*-
# Verifier driver: builds a model from a seed, calls fit or evaluate as the config says, writes
# {stats, params, state} as JSON to the path in argv[2]. It prints nothing itself, so the process
# output is only what the library printed. Run with the repo (or a git-archive copy) on sys.path.
import sys
import json
import hashlib

cfg  = json.loads(sys.argv[1])
out  = sys.argv[2]
root = sys.argv[3] if len(sys.argv) > 3 else None
if root:
    sys.path.insert(0, root)

import numpy as np
from ztlearn import backend as B

B.set_backend(cfg.get('backend', 'numpy'))
if cfg.get('diff'):
    B.set_differentiation(cfg['diff'])
B.seed(5)

from ztlearn.dl.layers import Dense
from ztlearn.dl.models import Sequential
from ztlearn.optimizers import register_opt

kind = cfg.get('kind', 'seq')
rs   = np.random.RandomState(0)
if kind == 'seq':
    m = Sequential()
    m.add(Dense(6, activation = 'relu', input_shape = (4,)))
    m.add(Dense(2, activation = 'softmax'))
    m.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
    x = rs.rand(20, 4)
    y = np.eye(2)[rs.randint(0, 2, 20)]
    vx, vy = rs.rand(10, 4), np.eye(2)[rs.randint(0, 2, 10)]
elif kind == 'gpt':
    from ztlearn.dl.models import GPT
    m = GPT(vocab_size = 7, max_length = 5, embedding_dim = 8, num_layers = 1, num_heads = 2)
    m.compile(optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
    x = rs.randint(0, 7, (12, 5)); y = rs.randint(0, 7, (12, 5))
    vx, vy = rs.randint(0, 7, (6, 5)), rs.randint(0, 7, (6, 5))
else:
    from ztlearn.dl.models import Transformer
    m = Transformer(source_vocab = 6, target_vocab = 6, source_length = 3, target_length = 3, embedding_dim = 8, num_layers = 1, num_heads = 2)
    m.compile(optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
    x = rs.randint(0, 6, (12, 6)); y = rs.randint(0, 6, (12, 3))
    vx, vy = rs.randint(0, 6, (6, 6)), rs.randint(0, 6, (6, 3))

extra = {}
if 'log' in cfg and cfg['log'] != 'omit':
    extra['log'] = cfg['log']
if 'verbose' in cfg:
    extra['verbose'] = cfg['verbose']

method = cfg.get('method', 'fit')
args   = cfg.get('positional')   # positional log test: pass log as the last positional argument
kw     = dict(shuffle_data = cfg.get('shuffle', True))
if cfg.get('valid') and method == 'fit':
    kw['validation_data'] = (vx, vy)

def digest():
    h = hashlib.sha256()
    for p in m.parameters():
        h.update(np.ascontiguousarray(B.to_numpy(p.value)).tobytes())
    return h.hexdigest()

before = digest()
try:
    if method == 'none':
        res = None
    elif method == 'fit':
        if args:
            res = m.fit(x, y, 4, cfg.get('epochs', 1), kw.get('validation_data', ()), kw['shuffle_data'], cfg.get('verbose', False), cfg['log'])
        else:
            res = m.fit(x, y, 4, cfg.get('epochs', 1), **kw, **extra)
    else:
        if args:
            res = m.evaluate(x, y, 4, kw['shuffle_data'], cfg.get('verbose', False), cfg['log'])
        else:
            res = m.evaluate(x, y, 4, **kw, **extra)
    err = None
except Exception as e:
    res = None
    err = '{}: {}'.format(type(e).__name__, e)

draw = float(B.to_numpy(B.uniform(0.0, 1.0, (1,)))[0])
json.dump({'stats': res, 'err': err, 'before': before, 'after': digest(), 'draw': draw}, open(out, 'w'), default = float)
