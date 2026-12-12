# -*- coding: utf-8 -*-
"""Shared helpers of the REFAC-005 acceptance tests. Only the public interface of the library is used
(numpy is used here to build inputs and to read and write test files, which is allowed in tests)."""

import copy
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))

MODEL_KINDS = ['mlp', 'cnn', 'emb', 'rnn', 'gru', 'lstm']
NO_DROPOUT  = ['emb', 'rnn', 'gru', 'lstm']


def run(cmd, timeout = 3000):
    env = {k: v for k, v in os.environ.items() if k not in ('ZTLEARN_BACKEND', 'PYTHONHASHSEED')}
    env['PYTHONPATH'] = os.pathsep.join([ROOT, env.get('PYTHONPATH', '')])
    env['MPLBACKEND'] = 'Agg'
    return subprocess.run(cmd, capture_output = True, text = True, env = env, cwd = ROOT, timeout = timeout)


# ------------------------------------------------------------------ models

def _compile(model, optimizer_name, compile_model):
    if compile_model:
        from ztlearn.optimizers import register_opt
        model.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = optimizer_name, lr = 0.01))
    return model


def make_mlp(optimizer_name = 'adam', dropout = True, width = 8, prefix = '', compile_model = True, bn = True, extra = False):
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense, Dropout, BatchNormalization
    model = Sequential(init_method = 'he_uniform', layer_prefix = prefix)
    model.add(Dense(width, activation = 'relu', input_shape = (6,)))
    if bn:
        model.add(BatchNormalization())
    if dropout:
        model.add(Dropout(0.2))
    if extra:
        model.add(Dense(width, activation = 'relu'))
    model.add(Dense(3, activation = 'softmax'))
    return _compile(model, optimizer_name, compile_model)


def make_cnn(optimizer_name = 'adam', dropout = True, prefix = '', compile_model = True):
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Conv2D, Dropout, BatchNormalization, MaxPooling2D, Flatten, Dense
    model = Sequential(init_method = 'he_uniform', layer_prefix = prefix)
    model.add(Conv2D(filters = 4, kernel_size = (3, 3), activation = 'relu', input_shape = (1, 8, 8), padding = 'same'))
    if dropout:
        model.add(Dropout(0.25))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size = (2, 2)))
    model.add(Flatten())
    model.add(Dense(10, activation = 'softmax'))
    return _compile(model, optimizer_name, compile_model)


def make_emb(optimizer_name = 'adam', prefix = '', compile_model = True):
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Embedding, Flatten, Dense
    model = Sequential(init_method = 'he_uniform', layer_prefix = prefix)
    model.add(Embedding(20, 4, input_length = 5))
    model.add(Flatten())
    model.add(Dense(3, activation = 'softmax'))
    return _compile(model, optimizer_name, compile_model)


def _make_recurrent(cls_name, optimizer_name, prefix, compile_model):
    from ztlearn.dl.models import Sequential
    from ztlearn.dl import layers
    from ztlearn.dl.layers import Activation
    model = Sequential(layer_prefix = prefix)
    model.add(getattr(layers, cls_name)(3, input_shape = (4, 3)))
    model.add(Activation('softmax'))
    return _compile(model, optimizer_name, compile_model)


def make_model(kind, optimizer_name = 'adam', prefix = '', compile_model = True, dropout = True):
    if kind == 'mlp':
        return make_mlp(optimizer_name, dropout = dropout, prefix = prefix, compile_model = compile_model)
    if kind == 'cnn':
        return make_cnn(optimizer_name, dropout = dropout, prefix = prefix, compile_model = compile_model)
    if kind == 'emb':
        return make_emb(optimizer_name, prefix = prefix, compile_model = compile_model)
    return _make_recurrent({'rnn': 'RNN', 'gru': 'GRU', 'lstm': 'LSTM'}[kind], optimizer_name, prefix, compile_model)


def make_data(kind, n = 24, seed = 7):
    rng = np.random.RandomState(seed)
    if kind == 'mlp':
        return rng.randn(n, 6), np.eye(3)[rng.randint(0, 3, n)]
    if kind == 'cnn':
        return rng.rand(n, 1, 8, 8), np.eye(10)[rng.randint(0, 10, n)]
    if kind == 'emb':
        return rng.randint(0, 20, (n, 5)).astype(np.float64), np.eye(3)[rng.randint(0, 3, n)]
    return rng.rand(n, 4, 3), np.eye(3)[rng.randint(0, 3, (n, 4))]


def train(model, kind, first = 0, count = 3, batch_size = 4):
    """ train_on_batch on batches first .. first + count - 1 of make_data(kind), no shuffling;
    epoch_num of batch i is i + 1 """
    x, y = make_data(kind)
    for i in range(first, first + count):
        s = slice(i * batch_size, (i + 1) * batch_size)
        model.train_on_batch(x[s], y[s], epoch_num = i + 1, batch_num = i, batch_size = batch_size)


def trained(kind, seed = 3, count = 3, **kwargs):
    from ztlearn import backend as B
    B.seed(seed)
    model = make_model(kind, **kwargs)
    train(model, kind, 0, count)
    return model


# ------------------------------------------------------------------ snapshots

def param_values(model):
    return {p.name: np.array(p.value, copy = True) for p in model.parameters()}


def buffer_values(model):
    out = {}
    for layer in model.layers:
        for k, v in layer.buffers().items():
            out['{}/{}'.format(layer.name, k)] = None if v is None else np.array(v, copy = True)
    return out


def snapshot(model, with_optimizer = True):
    snap = {'params': param_values(model), 'buffers': buffer_values(model)}
    if with_optimizer and getattr(model, 'optimizer', None) is not None:
        snap['optimizer'] = copy.deepcopy(model.optimizer.state_dict())
    return snap


def same_value(a, b):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same_value(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)
    return type(a) is type(b) and a == b


def assert_same_snapshot(before, after):
    assert before.keys() == after.keys()
    for part in before:
        assert same_value(before[part], after[part]), 'changed: ' + part


def read_npz(path):
    with np.load(str(path), allow_pickle = False) as f:
        return {k: f[k] for k in f.files}


def write_npz(path, arrays):
    """ write with numpy directly (to build files that other code could have written) """
    with open(str(path), 'wb') as f:
        np.savez(f, **arrays)
    return str(path)
