# -*- coding: utf-8 -*-
"""Shared helpers of the REFAC-008 acceptance tests. Only the public interface of the library is used (numpy is used
here to build inputs, to do finite differences and to read files, which is allowed in tests). torch is imported
lazily, inside functions."""

import contextlib
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))

MODEL_KINDS = ['mlp', 'cnn', 'emb', 'rnn', 'gru', 'lstm']


# ------------------------------------------------------------------ processes

def run(cmd, timeout = 6000, extra_env = None, drop_env = ('ZTLEARN_BACKEND', 'ZTLEARN_DIFF', 'PYTHONHASHSEED'), cwd = None):
    env = {k: v for k, v in os.environ.items() if k not in drop_env}
    env['PYTHONPATH'] = os.pathsep.join([ROOT, env.get('PYTHONPATH', '')])
    env['MPLBACKEND'] = 'Agg'
    env.update(extra_env or {})
    return subprocess.run(cmd, capture_output = True, text = True, env = env, cwd = cwd or ROOT, timeout = timeout)


def run_code(code, extra_env = None, timeout = 900):
    return run([sys.executable, '-c', code], timeout = timeout, extra_env = extra_env)


# ------------------------------------------------------------------ conversion and comparison

def is_tensor(x):
    import torch
    return isinstance(x, torch.Tensor)


def to_np(x):
    """ a numpy copy of a tensor, array, number or list, whatever the active backend """
    if hasattr(x, 'detach') and hasattr(x, 'cpu'):
        return np.array(x.detach().cpu().numpy(), copy = True)
    return np.array(x, copy = True)


def to_torch(x):
    """ numpy arrays (also inside lists and tuples) as independent tensors """
    import torch
    if isinstance(x, np.ndarray):
        return torch.from_numpy(np.array(x, copy = True))
    if isinstance(x, (list, tuple)):
        return type(x)(to_torch(v) for v in x)
    return x


def copy_args(x):
    if isinstance(x, np.ndarray):
        return x.copy()
    if isinstance(x, (list, tuple)):
        return type(x)(copy_args(v) for v in x)
    return x


def to_lists(x):
    """ arrays with at least one dimension and one element as nested lists """
    if isinstance(x, np.ndarray) and x.ndim >= 1 and x.size > 0:
        return x.tolist()
    if isinstance(x, (list, tuple)):
        return type(x)(to_lists(v) for v in x)
    return x


def tolerance(dtype_name):
    return 1e-12 if dtype_name == 'float64' else 1e-5


def assert_matches(got, ref, tensor = True, label = ''):
    """ got (a torch result) equals ref (the numpy backend's result) in shape, dtype name and value (spec 4.2) """
    if isinstance(ref, (tuple, list)):
        assert isinstance(got, (tuple, list)), '{} expected a sequence, got {}'.format(label, type(got))
        assert len(got) == len(ref), label
        for i, (g, r) in enumerate(zip(got, ref)):
            assert_matches(g, r, tensor, '{}[{}]'.format(label, i))
        return
    r = np.asarray(ref)
    if tensor:
        assert is_tensor(got), '{} result is {}, not a torch.Tensor'.format(label, type(got))
    g = to_np(got)
    assert g.shape == r.shape, '{} shape {} != {}'.format(label, g.shape, r.shape)
    assert g.dtype.name == r.dtype.name, '{} dtype {} != {}'.format(label, g.dtype.name, r.dtype.name)
    if r.dtype.kind in 'biu':
        assert np.array_equal(g, r), label
    elif r.size:
        tol   = tolerance(r.dtype.name)
        finite = r[np.isfinite(r)]
        scale = float(np.max(np.abs(finite))) if finite.size else 1.0
        assert np.allclose(g, r, rtol = tol, atol = tol * scale, equal_nan = True), \
            '{} max abs diff {:.3g}'.format(label, float(np.max(np.abs(g - r))))


def close(a, b, rtol = 1e-9, atol = 1e-12):
    a, b = to_np(a), to_np(b)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol = rtol, atol = atol, equal_nan = True))


def assert_close(a, b, rtol = 1e-9, atol = 1e-12, label = ''):
    a, b = to_np(a), to_np(b)
    assert a.shape == b.shape, '{} shapes {} {}'.format(label, a.shape, b.shape)
    assert np.allclose(a, b, rtol = rtol, atol = atol, equal_nan = True), \
        '{} max abs diff {:.3g}'.format(label, float(np.max(np.abs(a - b))) if a.size else 0.0)


# ------------------------------------------------------------------ backend switching

@contextlib.contextmanager
def using(name, floatx = None):
    """ the named backend is active inside the block (and the floatx given); the previous backend is restored """
    from ztlearn import backend as B
    previous = B.get_backend()
    B.set_backend(name)
    old = B.floatx()
    try:
        if floatx is not None:
            B.set_floatx(floatx)
        yield B
    finally:
        B.set_floatx(old)
        B.set_backend(previous)


def set_mode(mode):
    from ztlearn import backend as B
    B.set_differentiation(mode)


# ------------------------------------------------------------------ models (same architectures as REFAC-006/007)

def _compile(model, optimizer_name, compile_model, lr = 0.01):
    if compile_model:
        from ztlearn.optimizers import register_opt
        model.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = optimizer_name, lr = lr))
    return model


def make_mlp(optimizer_name = 'adam', dropout = True, prefix = '', compile_model = True):
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense, Dropout, BatchNormalization
    model = Sequential(init_method = 'he_uniform', layer_prefix = prefix)
    model.add(Dense(8, activation = 'relu', input_shape = (6,)))
    model.add(BatchNormalization())
    if dropout:
        model.add(Dropout(0.2))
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


def train(model, kind, first = 0, count = 3, batch_size = 4, n = 24):
    """ train_on_batch on batches first .. first + count - 1 of make_data(kind) (cycling), numpy arrays as data.
    epoch_num of batch i is i + 1. Returns the list of (loss, acc) """
    x, y    = make_data(kind, n)
    batches = n // batch_size
    out     = []
    for i in range(first, first + count):
        j = i % batches
        s = slice(j * batch_size, (j + 1) * batch_size)
        out.append(model.train_on_batch(x[s], y[s], epoch_num = i + 1, batch_num = i, batch_size = batch_size))
    return out


def batch(kind, i = 0, batch_size = 4):
    from ztlearn import backend as B
    x, y = make_data(kind)
    j    = i % (len(x) // batch_size)
    s    = slice(j * batch_size, (j + 1) * batch_size)
    return B.asarray(x[s], dtype = B.floatx()), B.asarray(y[s], dtype = B.floatx())


def param_list(model):
    """ numpy copies of every parameter value, in model order """
    return [to_np(p.value) for p in model.parameters()]


def param_dict(model):
    return {p.name: to_np(p.value) for p in model.parameters()}


def set_params(model, arrays):
    """ overwrite every parameter value in place, in model order, from numpy arrays """
    from ztlearn import backend as B
    ps = model.parameters()
    assert len(ps) == len(arrays)
    for p, a in zip(ps, arrays):
        p.value[...] = B.asarray(a, dtype = B.dtype(p.value))


def build_copy(kind, arrays, backend_name, mode, floatx, **kwargs):
    """ with backend_name active: the model of `kind` built with its weights set from arrays (numpy). The caller keeps
    the backend active while the model is used """
    from ztlearn import backend as B
    B.set_backend(backend_name)
    B.set_floatx(floatx)
    set_mode(mode)
    B.seed(3)
    model = make_model(kind, **kwargs)
    set_params(model, arrays)
    return model


def snapshot_optimizer(model):
    import copy
    return copy.deepcopy(model.optimizer.state_dict())


# ------------------------------------------------------------------ a layer without backward (as REFAC-007)

def user_layer_class(with_unused = False):
    from ztlearn import backend as B
    from ztlearn.dl.layers import Layer

    class ScaledTanhDense(Layer):
        """ only create_parameters, forward and parameters; no backward """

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
            if with_unused:
                self.add_parameter('unused', B.ones((2, 2)))

        def forward(self, inputs, training = False):
            return self.scale * B.tanh(B.matmul(inputs, self.weights.value) + self.bias.value)

    return ScaledTanhDense


def user_model(with_unused = False):
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense
    from ztlearn.optimizers import register_opt
    model = Sequential(init_method = 'he_uniform')
    model.add(user_layer_class(with_unused)(6, input_shape = (6,)))
    model.add(Dense(3, activation = 'softmax'))
    model.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = 'adam', lr = 0.02))
    return model


# ------------------------------------------------------------------ layers (layer set L) as REFAC-006

def layer_cases():
    """ case id -> (factory, per-sample input shape, batch size, input scale, integer inputs?). Dropout has rate 0 so that
    no random draw decides the result (AC-11) """
    from ztlearn.dl.layers import (Dense, Dropout, Flatten, Reshape, Activation, UpSampling2D, Embedding, MaxPooling2D,
                                   AveragePool2D, Conv2D, ConvLoop2D, BatchNormalization, LayerNormalization1D,
                                   RNN, GRU, LSTM)
    return {
        'Dense'                 : (lambda: Dense(3),                                                      (4,),      3, 1.0, False),
        'Activation'            : (lambda: Activation('tanh'),                                            (5,),      3, 1.0, False),
        'Dropout'               : (lambda: Dropout(0.0),                                                  (6,),      4, 1.0, False),
        'Flatten'               : (lambda: Flatten(),                                                     (2, 3, 3), 2, 1.0, False),
        'Reshape'               : (lambda: Reshape((3, 2)),                                               (6,),      2, 1.0, False),
        'UpSampling2D'          : (lambda: UpSampling2D((2, 2)),                                          (2, 3, 3), 2, 1.0, False),
        'MaxPooling2D'          : (lambda: MaxPooling2D(pool_size = (2, 2)),                              (2, 4, 4), 2, 1.0, False),
        'AveragePool2D'         : (lambda: AveragePool2D(pool_size = (2, 2)),                             (2, 4, 4), 2, 1.0, False),
        'Conv2D'                : (lambda: Conv2D(filters = 3, kernel_size = (3, 3), padding = 'same'),   (2, 5, 5), 2, 1.0, False),
        'ConvLoop2D'            : (lambda: ConvLoop2D(filters = 2, kernel_size = (3, 3)),                 (2, 6, 6), 2, 1.0, False),
        'Embedding'             : (lambda: Embedding(5, 3, input_length = 4),                             (4,),      2, 1.0, True),
        'BatchNormalization-1d' : (lambda: BatchNormalization(),                                          (3,),      4, 1.0, False),
        'BatchNormalization-3d' : (lambda: BatchNormalization(),                                          (2, 3, 3), 3, 1.0, False),
        'LayerNormalization1D'  : (lambda: LayerNormalization1D(),                                        (4,),      3, 1.0, False),
        'RNN'                   : (lambda: RNN(3, activation = 'tanh'),                                   (3, 4),    2, 0.5, False),
        'GRU'                   : (lambda: GRU(3, activation = 'tanh'),                                   (3, 4),    2, 0.5, False),
        'LSTM'                  : (lambda: LSTM(3, activation = 'tanh'),                                  (3, 4),    2, 0.5, False),
    }


LAYER_IDS = ['Dense', 'Activation', 'Dropout', 'Flatten', 'Reshape', 'UpSampling2D', 'MaxPooling2D', 'AveragePool2D', 'Conv2D',
             'ConvLoop2D', 'Embedding', 'BatchNormalization-1d', 'BatchNormalization-3d', 'LayerNormalization1D', 'RNN', 'GRU',
             'LSTM']


def layer_param_values(shape_list, seed = 11):
    """ uniform [-0.5, 0.5) numpy values for a list of parameter shapes """
    rng = np.random.RandomState(seed)
    return [rng.uniform(-0.5, 0.5, s) for s in shape_list]


def build_layer(case, values = None, seed = 11):
    """ build the layer of the case on the active backend; every parameter is overwritten in place with `values` (numpy
    arrays in parameter order) or with uniform values in [-0.5, 0.5). returns (layer, the numpy values) """
    from ztlearn import backend as B
    factory, shape, _, _, _ = layer_cases()[case]
    layer = factory()
    if hasattr(layer, 'weight_initializer'):
        layer.weight_initializer = 'he_uniform'
    layer.build(shape)
    if values is None:
        values = layer_param_values([tuple(B.shape(p.value)) for p in layer.parameters()], seed)
    for p, v in zip(layer.parameters(), values):
        p.value[...] = B.asarray(v, dtype = B.dtype(p.value))
    return layer, values


def layer_inputs(case, seed = 3):
    _, shape, batch_size, scale, ints = layer_cases()[case]
    rng = np.random.RandomState(seed)
    if ints:
        return rng.randint(0, 5, size = (batch_size,) + shape)
    return scale * rng.randn(batch_size, *shape)


def fd_grad(f, x, eps = 1e-6):
    """ central finite differences of the scalar function f(numpy array) at x (float64) """
    x    = np.array(x, dtype = np.float64, copy = True)
    grad = np.zeros(x.shape)
    for idx in np.ndindex(*x.shape):
        old    = x[idx]
        x[idx] = old + eps
        plus   = f(x)
        x[idx] = old - eps
        minus  = f(x)
        x[idx] = old
        grad[idx] = (plus - minus) / (2. * eps)
    return grad


def forbid_manual_backward(monkeypatch, model):
    """ every layer backward of the model, every activation backward and derivative and every objective backward and
    derivative is replaced by a function that raises """
    from ztlearn.activations import ActivationFunction
    from ztlearn.objectives import ObjectiveFunction

    def raiser(*args, **kwargs):
        raise AssertionError('a hand-written backward pass was called in auto mode')

    for cls in {type(layer) for layer in model.layers}:
        monkeypatch.setattr(cls, 'backward', raiser)
    monkeypatch.setattr(ActivationFunction, 'backward', raiser)
    for cls in ActivationFunction._functions.values():
        for attr in ('derivative', 'backward'):
            if attr in cls.__dict__:
                monkeypatch.setattr(cls, attr, raiser)
    monkeypatch.setattr(ObjectiveFunction, 'backward', raiser)
    for cls in ObjectiveFunction._functions.values():
        for attr in ('derivative', 'backward'):
            if attr in cls.__dict__:
                monkeypatch.setattr(cls, attr, raiser)


def tensors_in(obj, seen = None, depth = 0):
    """ every torch tensor reachable from obj through dicts, lists, tuples and the __dict__ of plain objects """
    import torch
    seen = set() if seen is None else seen
    if id(obj) in seen or depth > 6:
        return []
    seen.add(id(obj))
    if isinstance(obj, torch.Tensor):
        return [obj]
    out = []
    if isinstance(obj, dict):
        for v in obj.values():
            out += tensors_in(v, seen, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out += tensors_in(v, seen, depth + 1)
    elif hasattr(obj, '__dict__') and not isinstance(obj, type):
        for v in vars(obj).values():
            out += tensors_in(v, seen, depth + 1)
    return out


def assert_graph_free(model, what = 'model'):
    """ no parameter value, buffer or layer attribute requires grad or holds a graph """
    for p in model.parameters():
        assert not p.value.requires_grad and p.value.grad_fn is None, p.name
        if p.grad is not None:
            assert not p.grad.requires_grad and p.grad.grad_fn is None, p.name + ' grad'
    for layer in model.layers:
        for t in tensors_in(layer):
            assert not t.requires_grad and t.grad_fn is None, 'an attribute of layer {} holds a graph'.format(layer.name)
