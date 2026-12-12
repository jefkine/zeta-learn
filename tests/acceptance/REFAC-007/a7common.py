# -*- coding: utf-8 -*-
"""Shared helpers of the REFAC-007 acceptance tests. Only the public interface of the library is used.
The model builders are also used by gen_recorded.py, which records the numbers of commit 23a88c2 (AC-10)."""

import gc
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))

MODEL_KINDS = ['mlp', 'cnn', 'emb', 'rnn', 'gru', 'lstm']


def run(cmd, timeout = 6000, extra_env = None, drop_env = ('ZTLEARN_BACKEND', 'ZTLEARN_DIFF', 'PYTHONHASHSEED')):
    env = {k: v for k, v in os.environ.items() if k not in drop_env}
    env['PYTHONPATH'] = os.pathsep.join([ROOT, env.get('PYTHONPATH', '')])
    env['MPLBACKEND'] = 'Agg'
    env.update(extra_env or {})
    return subprocess.run(cmd, capture_output = True, text = True, env = env, cwd = ROOT, timeout = timeout)


def set_mode(mode):
    from ztlearn import backend as B
    B.set_differentiation(mode)


def live_variables():
    from ztlearn import autodiff
    gc.collect()
    return sum(1 for o in gc.get_objects() if isinstance(o, autodiff.Variable))


# ------------------------------------------------------------------ models (same as REFAC-006's)

def _compile(model, optimizer_name, compile_model):
    if compile_model:
        from ztlearn.optimizers import register_opt
        model.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = optimizer_name, lr = 0.01))
    return model


def make_mlp(optimizer_name = 'adam', prefix = '', compile_model = True):
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense, Dropout, BatchNormalization
    model = Sequential(init_method = 'he_uniform', layer_prefix = prefix)
    model.add(Dense(8, activation = 'relu', input_shape = (6,)))
    model.add(BatchNormalization())
    model.add(Dropout(0.2))
    model.add(Dense(3, activation = 'softmax'))
    return _compile(model, optimizer_name, compile_model)


def make_cnn(optimizer_name = 'adam', prefix = '', compile_model = True):
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Conv2D, Dropout, BatchNormalization, MaxPooling2D, Flatten, Dense
    model = Sequential(init_method = 'he_uniform', layer_prefix = prefix)
    model.add(Conv2D(filters = 4, kernel_size = (3, 3), activation = 'relu', input_shape = (1, 8, 8), padding = 'same'))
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


def make_model(kind, optimizer_name = 'adam', prefix = '', compile_model = True):
    if kind == 'mlp':
        return make_mlp(optimizer_name, prefix, compile_model)
    if kind == 'cnn':
        return make_cnn(optimizer_name, prefix, compile_model)
    if kind == 'emb':
        return make_emb(optimizer_name, prefix, compile_model)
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


def batch(kind, i = 0, batch_size = 4):
    """ batch i of make_data(kind), cycling, converted to floatx """
    from ztlearn import backend as B
    x, y = make_data(kind)
    j    = i % (len(x) // batch_size)
    s    = slice(j * batch_size, (j + 1) * batch_size)
    return B.asarray(x[s], dtype = B.floatx()), B.asarray(y[s], dtype = B.floatx())


def train(model, kind, count, batch_size = 4):
    out = []
    for i in range(count):
        x, y = batch(kind, i, batch_size)
        out.append(model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = batch_size))
    return out


def fresh(kind, mode = 'manual', build_seed = 3, run_seed = 5, **kwargs):
    """ a model built under build_seed, then the generator is reseeded with run_seed: two calls give identical copies """
    from ztlearn import backend as B
    set_mode(mode)
    B.seed(build_seed)
    model = make_model(kind, **kwargs)
    B.seed(run_seed)
    return model


# ------------------------------------------------------------------ snapshots

def param_values(model):
    return {p.name: np.array(p.value, copy = True) for p in model.parameters()}


def param_grads(model):
    return {p.name: (None if p.grad is None else np.array(p.grad, copy = True)) for p in model.parameters() if p.trainable}


def buffer_values(model):
    out = {}
    for layer in model.layers:
        for k, v in layer.buffers().items():
            out['{}/{}'.format(layer.name, k)] = None if v is None else np.array(v, copy = True)
    return out


def next_draw(n = 5):
    from ztlearn import backend as B
    return np.array(B.uniform(0., 1., (n,)), copy = True)


def same_exactly(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)


def same_tree(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same_tree(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same_tree(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return same_exactly(a, b)
    return a == b


def reference_gradients(kind, x, y, **kwargs):
    """ on an identically seeded copy: plain forward, objective, model.backward. returns (model, loss, acc, grads) """
    from ztlearn import backend as B
    model = fresh(kind, 'manual', **kwargs)
    p     = model.forward(x, True)
    loss  = float(B.mean(model.objective.forward(p, y)))
    acc   = float(model.objective.accuracy(p, y))
    model.backward(model.objective.backward(p, y))
    return model, loss, acc, param_grads(model)


# ------------------------------------------------------------------ a layer without backward

def user_layer_class():
    from ztlearn import backend as B
    from ztlearn.dl.layers import Layer

    class ScaledTanhDense(Layer):
        """ only build / create_parameters, forward and parameters; no backward """

        def __init__(self, units, scale = 1.5, input_shape = None):
            self.units       = units
            self.scale       = scale
            self.input_shape = input_shape

        @property
        def output_shape(self):
            return (self.units,)

        def create_parameters(self):
            self.add_parameter('weights', self.initial_weights((self.input_shape[0], self.units)))
            self.add_parameter('bias', B.zeros((1, self.units)))

        def forward(self, inputs, training = False):
            return self.scale * B.tanh(B.matmul(inputs, self.weights.value) + self.bias.value)

    return ScaledTanhDense


def user_model():
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense
    from ztlearn.optimizers import register_opt
    model = Sequential(init_method = 'he_uniform')
    model.add(user_layer_class()(6, input_shape = (6,)))
    model.add(Dense(3, activation = 'softmax'))
    model.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = 'adam', lr = 0.02))
    return model
