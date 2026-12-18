# -*- coding: utf-8 -*-
"""Shared helpers of the REFAC-006 acceptance tests. Only the public interface of the library is used
(numpy is used here to build inputs and to do finite differences, which is allowed in tests)."""

import contextlib
import gc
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


def run_code(code, extra_env = None, timeout = 600):
    return run([sys.executable, '-c', code], timeout = timeout, extra_env = extra_env)


# ------------------------------------------------------------------ mode

def set_mode(mode):
    from ztlearn import backend as B
    B.set_differentiation(mode)


def is_plain(value):
    """ a plain numpy array or numpy scalar (not a Variable) """
    from ztlearn import autodiff
    return not isinstance(value, autodiff.Variable) and isinstance(value, (np.ndarray, np.generic))


class VariableCounter:
    """ counts the constructor calls of autodiff.Variable while active """

    def __init__(self):
        self.count = 0

    def __enter__(self):
        from ztlearn import autodiff
        self.cls      = autodiff.Variable
        self.original = self.cls.__dict__['__init__'] if '__init__' in self.cls.__dict__ else None
        counter       = self
        original      = self.cls.__init__

        def counting(this, *args, **kwargs):
            counter.count += 1
            return original(this, *args, **kwargs)

        self.cls.__init__ = counting
        return self

    def __exit__(self, *exc):
        if self.original is None:
            del self.cls.__init__
        else:
            self.cls.__init__ = self.original
        return False


def live_variables():
    from ztlearn import autodiff
    gc.collect()
    return sum(1 for o in gc.get_objects() if isinstance(o, autodiff.Variable))


# ------------------------------------------------------------------ finite differences and tape

def fd_grad(f, x, eps = 1e-6):
    """ central finite differences of the scalar function f(array) at x (float64) """
    x    = np.array(x, dtype = np.float64, copy = True)
    grad = np.zeros(x.shape)
    for idx in np.ndindex(*x.shape):
        old     = x[idx]
        x[idx]  = old + eps
        plus    = f(x)
        x[idx]  = old - eps
        minus   = f(x)
        x[idx]  = old
        grad[idx] = (plus - minus) / (2. * eps)
    return grad


def tape_grads(fn, arrays):
    """ gradients of the scalar-valued fn (Variables in, Variable out) at plain arrays, from the tape """
    from ztlearn import autodiff
    variables = [autodiff.Variable(np.array(a, copy = True)) for a in arrays]
    with autodiff.record():
        out = fn(*variables)
    assert isinstance(out, autodiff.Variable), 'the result of the traced function is not a Variable'
    autodiff.backward(out, variables)
    return [v.grad for v in variables]


def check_function(fn, arrays, atol = 1e-6, seed = 99):
    """ gradient of B.sum(fn(*arrays) * r) from the tape against central finite differences, for every array.
    fn takes the arrays and returns an array (a Variable when called with Variables). Requires auto mode. """
    from ztlearn import backend as B
    from ztlearn import autodiff
    arrays = [np.array(a, dtype = np.float64, copy = True) for a in arrays]
    plain  = fn(*arrays)
    assert is_plain(plain) or isinstance(plain, (float, int)), 'plain arguments did not give a plain result'
    r = np.random.RandomState(seed).uniform(-1., 1., np.shape(plain))

    def traced(*variables):
        out = fn(*variables)
        assert isinstance(out, autodiff.Variable), 'a differentiable function did not return a Variable'
        return B.sum(out * r)

    grads = tape_grads(traced, arrays)
    for i, (g, a) in enumerate(zip(grads, arrays)):
        assert is_plain(g) and g.shape == a.shape, 'gradient {} has the wrong type or shape'.format(i)

        def scalar(value, i = i):
            args    = list(arrays)
            args[i] = value
            return float(np.sum(np.asarray(fn(*args)) * r))

        num = fd_grad(scalar, a)
        assert np.allclose(g, num, rtol = 0, atol = atol), 'argument {}: max abs diff {:.3g}'.format(i, np.max(np.abs(g - num)))


# ------------------------------------------------------------------ models

def _compile(model, optimizer_name, compile_model):
    if compile_model:
        from ztlearn.optimizers import register_opt
        model.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = optimizer_name, lr = 0.01))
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
    """ train_on_batch on batches first .. first + count - 1 of make_data(kind) (cycling through the data),
    epoch_num of batch i is i + 1. Returns the list of (loss, acc) """
    x, y    = make_data(kind, n)
    batches = n // batch_size
    out     = []
    for i in range(first, first + count):
        j = i % batches
        s = slice(j * batch_size, (j + 1) * batch_size)
        out.append(model.train_on_batch(x[s], y[s], epoch_num = i + 1, batch_num = i, batch_size = batch_size))
    return out


def train_fixed(model, kind, count, batch_size = 4):
    """ train_on_batch count times on the first batch """
    x, y = make_data(kind)
    return [model.train_on_batch(x[:batch_size], y[:batch_size], epoch_num = i + 1, batch_num = i, batch_size = batch_size)
            for i in range(count)]


def run_mode(kind, mode, seed = 3, count = 1, **kwargs):
    """ set the mode, B.seed(seed), build the model, train count batches. returns (model, [(loss, acc), ...]) """
    from ztlearn import backend as B
    set_mode(mode)
    B.seed(seed)
    model = make_model(kind, **kwargs)
    return model, train(model, kind, 0, count)


# ------------------------------------------------------------------ snapshots and comparison

def param_values(model):
    return {p.name: np.array(p.value, copy = True) for p in model.parameters()}


def buffer_values(model):
    out = {}
    for layer in model.layers:
        for k, v in layer.buffers().items():
            out['{}/{}'.format(layer.name, k)] = None if v is None else np.array(v, copy = True)
    return out


def assert_close_dicts(a, b, rtol = 1e-9, atol = 1e-12):
    assert a.keys() == b.keys()
    for k in a:
        if a[k] is None or b[k] is None:
            assert a[k] is None and b[k] is None, k
        else:
            assert np.allclose(a[k], b[k], rtol = rtol, atol = atol), '{}: max abs diff {:.3g}'.format(k, np.max(np.abs(a[k] - b[k])))


def same_exactly(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)


def forbid_manual_backward(monkeypatch, model):
    """ replace every layer backward of the model, every activation backward and derivative and every
    objective backward and derivative by functions that raise """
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


# ------------------------------------------------------------------ layers (layer set L)

def layer_cases():
    """ case id -> (factory, per-sample input shape, batch size, input scale, integer inputs?).
    The configurations of REFAC-004's acceptance tests (carried REFAC-002 helpers) plus the layers it has no
    configuration for. ConvToeplitzMat is not in this table: it has no hand-written backward (AC-28). """
    from ztlearn.dl.layers import (Dense, Dropout, Flatten, Reshape, Activation, UpSampling2D, Embedding, MaxPooling2D,
                                   AveragePool2D, Conv2D, ConvLoop2D, BatchNormalization, LayerNormalization1D,
                                   RNN, GRU, LSTM, Stack, Residual)
    import ztlearn.dl.layers as layers_module   # FEAT-003: the two new classes are looked up when a case is built, not when the table is

    def new_layer(name):
        return lambda: getattr(layers_module, name)()

    def tied_dense():
        # FEAT-011 section 7: TiedDense on a built Embedding (5 tokens, width 4, seeded values), looked up when the case is built
        embedding = layers_module.Embedding(5, 4, input_length = 3)
        embedding.weight_initializer = 'he_uniform'
        embedding.build((3,))
        from ztlearn import backend as B
        embedding.weights.value[...] = B.asarray(np.random.RandomState(17).uniform(-0.5, 0.5, (5, 4)), dtype = B.dtype(embedding.weights.value))
        return layers_module.TiedDense(embedding)

    # FEAT-014 section 7: CrossAttention and DecoderBlock take the pair [x, context]. PairOf is a small layer that holds one of them and gives it
    # [x, x], so that the case is a layer of one input like the others; the class is looked up when the case is built, not when the table is made.
    class PairOf(layers_module.Layer):
        def __init__(self, name, *args):
            self.target, self.args = name, args

        def create_parameters(self):
            shape      = tuple(self.input_shape)
            self.inner = self.build_sublayer('inner', getattr(layers_module, self.target)(*self.args), [shape, shape])

        def forward(self, inputs, training = False):
            return self.inner.forward([inputs, inputs], training)

        def backward(self, grad):
            grad_x, grad_context = self.inner.backward(grad)
            return grad_x + grad_context

    return {
        'Dense'                 : (lambda: Dense(3),                                                      (4,),      3, 1.0, False),
        'Activation'            : (lambda: Activation('tanh'),                                            (5,),      3, 1.0, False),
        'Dropout'               : (lambda: Dropout(0.3),                                                  (6,),      4, 1.0, False),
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
        'Stack'                 : (lambda: Stack(Dense(5, activation = 'tanh'), Dense(3)),                (4,),      3, 1.0, False),
        'Residual'              : (lambda: Residual(Dense(4, activation = 'tanh'), Dense(4)),             (4,),      3, 1.0, False),
        'LayerNormalization'    : (new_layer('LayerNormalization'),                                         (3, 4),    2, 1.0, False),
        'RMSNorm'               : (new_layer('RMSNorm'),                                                    (3, 4),    2, 1.0, False),
        # FEAT-005 section 7: the two attention layers, looked up when a case is built (MultiHeadAttention needs num_heads, so it has its own lambda)
        'Attention'             : (lambda: layers_module.Attention(),                                       (3, 4),    2, 0.5, False),
        'MultiHeadAttention'    : (lambda: layers_module.MultiHeadAttention(2),                             (3, 4),    2, 0.5, False),
        # FEAT-006 section 7: the four transformer layers, looked up when a case is built (TransformerBlock needs num_heads, so it has its own lambda)
        'FeedForward'           : (lambda: layers_module.FeedForward(),                                     (3, 4),    2, 0.5, False),
        'TransformerBlock'      : (lambda: layers_module.TransformerBlock(2),                               (3, 4),    2, 0.5, False),
        'PositionalEmbedding'   : (lambda: layers_module.PositionalEmbedding(),                             (3, 4),    2, 0.5, False),
        'PositionalEncoding'    : (lambda: layers_module.PositionalEncoding(),                              (3, 4),    2, 0.5, False),
        # FEAT-009 section 7: MixtureOfExperts, looked up when a case is built; top_k = None (every expert kept, no tie in a kept set)
        'MixtureOfExperts'      : (lambda: layers_module.MixtureOfExperts(3),                               (3, 4),    2, 0.5, False),
        # FEAT-011 section 7: TiedDense on a built Embedding, input (T, D) with D = the embedding width
        'TiedDense'             : (tied_dense,                                                              (3, 4),    2, 0.5, False),
        # FEAT-014 section 7: the two-input layers, each held by PairOf (which gives it [x, x]), looked up when a case is built
        'CrossAttention'        : (lambda: PairOf('CrossAttention', 2),                                     (3, 4),    2, 0.5, False),
        'DecoderBlock'          : (lambda: PairOf('DecoderBlock', 2),                                       (3, 4),    2, 0.5, False),
        # FEAT-015 section 7: EncoderDecoder on integer tokens (3 source and 3 target positions, vocabularies of 5), looked up when a case is built
        'EncoderDecoder'        : (lambda: layers_module.EncoderDecoder(5, 5, 3, 4, 1, 2),                  (6,),      2, 1.0, True),
    }


def build_layer(layer, shape, seed = 11):
    """ build a layer on a per-sample shape and overwrite every parameter in place with uniform values in
    [-0.5, 0.5) so that biases are not all zero """
    if hasattr(layer, 'weight_initializer'):
        layer.weight_initializer = 'he_uniform'
    layer.build(shape)
    rng = np.random.RandomState(seed)
    for p in layer.parameters():
        p.value[...] = rng.uniform(-0.5, 0.5, p.value.shape)
    return layer


def layer_inputs(shape, batch, scale, ints, seed = 3):
    rng = np.random.RandomState(seed)
    if ints:
        return rng.randint(0, 5, size = (batch,) + shape)
    return scale * rng.randn(batch, *shape)
