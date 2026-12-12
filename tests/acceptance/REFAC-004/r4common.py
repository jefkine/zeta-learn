# -*- coding: utf-8 -*-
"""Shared helpers of the REFAC-004 acceptance tests (conftest.py puts this folder on sys.path, and
the subprocess tests put it on PYTHONPATH). Only the public interface of the library is used."""

import json
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))

MODEL_KINDS = ['mlp', 'cnn', 'rnn', 'gru', 'lstm']


# ------------------------------------------------------------------ processes

def run_python(code, timeout = 600, extra_env = None):
    """ run code in a fresh interpreter with the repository and this folder importable """
    env = {k: v for k, v in os.environ.items() if k not in ('ZTLEARN_BACKEND', 'PYTHONHASHSEED')}
    env['PYTHONPATH'] = os.pathsep.join([ROOT, HERE, env.get('PYTHONPATH', '')])
    env['MPLBACKEND'] = 'Agg'
    env.update(extra_env or {})
    return subprocess.run([sys.executable, '-c', code], capture_output = True, text = True, env = env,
                          cwd = ROOT, timeout = timeout)


def result_of(proc):
    """ the JSON after the last 'RESULT:' marker of the output of a subprocess """
    assert proc.returncode == 0, proc.stdout[-1500:] + proc.stderr[-2500:]
    lines = [l for l in proc.stdout.splitlines() if l.startswith('RESULT:')]
    assert lines, proc.stdout[-1500:] + proc.stderr[-1500:]
    return json.loads(lines[-1][len('RESULT:'):])


# ------------------------------------------------------------------ models and data (float64 numpy data)

def _compile(model, optimizer_name, lr = 0.01):
    from ztlearn.optimizers import register_opt
    model.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = optimizer_name, lr = lr))
    return model


def make_mlp(optimizer_name = 'adam'):
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense, Dropout, BatchNormalization
    model = Sequential(init_method = 'he_uniform')
    model.add(Dense(8, activation = 'relu', input_shape = (6,)))
    model.add(BatchNormalization())
    model.add(Dropout(0.2))
    model.add(Dense(3, activation = 'softmax'))
    return _compile(model, optimizer_name)


def make_cnn(optimizer_name = 'adam'):
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Conv2D, Dropout, BatchNormalization, MaxPooling2D, Flatten, Dense
    model = Sequential(init_method = 'he_uniform')
    model.add(Conv2D(filters = 4, kernel_size = (3, 3), activation = 'relu', input_shape = (1, 8, 8), padding = 'same'))
    model.add(Dropout(0.25))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size = (2, 2)))
    model.add(Flatten())
    model.add(Dense(10, activation = 'softmax'))
    return _compile(model, optimizer_name)


def _make_recurrent(cls_name, optimizer_name):
    from ztlearn.dl.models import Sequential
    from ztlearn.dl import layers
    from ztlearn.dl.layers import Activation
    model = Sequential()
    model.add(getattr(layers, cls_name)(3, input_shape = (4, 3)))
    model.add(Activation('softmax'))
    return _compile(model, optimizer_name)


def make_rnn(optimizer_name = 'adam'):
    return _make_recurrent('RNN', optimizer_name)


def make_gru(optimizer_name = 'adam'):
    return _make_recurrent('GRU', optimizer_name)


def make_lstm(optimizer_name = 'adam'):
    return _make_recurrent('LSTM', optimizer_name)


MAKERS = {'mlp': make_mlp, 'cnn': make_cnn, 'rnn': make_rnn, 'gru': make_gru, 'lstm': make_lstm}


def make_data(kind, n = 12, seed = 7):
    """ float64 inputs and float64 one-hot labels for the model of that kind """
    rng = np.random.RandomState(seed)
    if kind == 'mlp':
        return rng.randn(n, 6), np.eye(3)[rng.randint(0, 3, n)]
    if kind == 'cnn':
        return rng.rand(n, 1, 8, 8), np.eye(10)[rng.randint(0, 10, n)]
    return rng.rand(n, 4, 3), np.eye(3)[rng.randint(0, 3, (n, 4))]


def fit_losses(kind, seed, epochs = 3, batch_size = 5):
    """ B.seed(seed), build the model, fit with shuffling; the list of training losses """
    from ztlearn import backend as B
    B.seed(seed)
    model = MAKERS[kind]()
    x, y  = make_data(kind)
    stats = model.fit(x, y, batch_size = batch_size, epochs = epochs, shuffle_data = True)
    return [float(v) for v in stats['train_loss']]


def draw_sequence(seed):
    """ B.seed(seed), then a fixed sequence of draws, as JSON-able lists """
    from ztlearn import backend as B
    B.seed(seed)
    return {'normal'       : np.asarray(B.normal(size = (3,))).tolist(),
            'uniform'      : np.asarray(B.uniform(size = (3,))).tolist(),
            'dropout_mask' : np.asarray(B.dropout_mask((2, 3), 0.5)).tolist(),
            'permutation'  : np.asarray(B.permutation(6)).tolist(),
            'randint'      : np.asarray(B.randint(0, 1000, size = (4,))).tolist(),
            'normal2'      : np.asarray(B.normal(size = (2,))).tolist()}


# ------------------------------------------------------------------ the in-place-or-return group

def inplace_group():
    """ names listed under the '# in-place-or-return' comment of numpy_backend.__all__ (read from the
    source text); iadd, isub and imul are always part of it """
    from ztlearn.backend import numpy_backend
    with open(numpy_backend.__file__, encoding = 'utf-8') as f:
        text = f.read()
    names = {'iadd', 'isub', 'imul'}
    m = re.search(r'#\s*in-place-or-return[^\n]*\n(.*?)\n\s*\n', text, re.S)
    if m:
        names |= set(re.findall(r"'(\w+)'", m.group(1)))
    return names
