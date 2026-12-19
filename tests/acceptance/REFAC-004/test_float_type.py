# -*- coding: utf-8 -*-
"""REFAC-004 acceptance tests: the float type (AC-01 .. AC-08)."""

import inspect
import math

import numpy as np
import pytest

import r4common as common

F32, F64 = np.dtype('float32'), np.dtype('float64')

CREATORS = {
    'zeros'        : lambda B, **kw: B.zeros((2, 3), **kw),
    'ones'         : lambda B, **kw: B.ones((2, 3), **kw),
    'empty'        : lambda B, **kw: B.empty((2, 3), **kw),
    'full'         : lambda B, **kw: B.full((2, 3), 1.5, **kw),
    'eye'          : lambda B, **kw: B.eye(3, **kw),
    'normal'       : lambda B, **kw: B.normal(0.0, 1.0, (2, 3), **kw),
    'uniform'      : lambda B, **kw: B.uniform(0.0, 1.0, (2, 3), **kw),
    'dropout_mask' : lambda B, **kw: B.dropout_mask((2, 3), 0.5, **kw),
}


# ------------------------------------------------------------------ AC-01

def test_ac01_default_floatx_in_a_fresh_process_is_float32():
    """AC-01: in a fresh process B.floatx() == 'float32' and the creators return float32."""
    code = ("import json; from ztlearn import backend as B\n"
            "names = ['zeros', 'ones', 'empty', 'full', 'eye', 'normal', 'uniform', 'dropout_mask']\n"
            "out = {'floatx': B.floatx(),\n"
            "       'zeros': str(B.zeros((2,)).dtype), 'ones': str(B.ones((2,)).dtype),\n"
            "       'empty': str(B.empty((2,)).dtype), 'full': str(B.full((2,), 1.0).dtype),\n"
            "       'eye': str(B.eye(2).dtype), 'normal': str(B.normal(size = (2,)).dtype),\n"
            "       'uniform': str(B.uniform(size = (2,)).dtype), 'dropout_mask': str(B.dropout_mask((2,), 0.5).dtype)}\n"
            "print('RESULT:' + json.dumps(out))\n")
    out = common.result_of(common.run_python(code))
    assert out.pop('floatx') == 'float32'
    assert set(out.values()) == {'float32'}, out


@pytest.mark.parametrize('name', sorted(CREATORS))
def test_ac01_creators_follow_floatx_and_explicit_dtype_wins(floatx_state, name):
    """AC-01: no dtype gives floatx(); an explicit dtype wins under both settings."""
    B = floatx_state
    B.set_floatx('float32')
    assert CREATORS[name](B).dtype == F32
    assert CREATORS[name](B, dtype = 'float64').dtype == F64
    B.set_floatx('float64')
    assert CREATORS[name](B).dtype == F64
    assert CREATORS[name](B, dtype = 'float32').dtype == F32
    assert B.floatx() == 'float64'


def test_ac01_parameters_are_created_in_floatx(floatx_state):
    """FR-01 / AC-01: layer parameters are created in floatx()."""
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense
    B = floatx_state
    for name, dtype in (('float32', F32), ('float64', F64)):
        B.set_floatx(name)
        model = Sequential(init_method = 'he_uniform')
        model.add(Dense(3, input_shape = (4,)))
        assert [p.value.dtype for p in model.parameters()] == [dtype, dtype]


def test_ac01_set_floatx_still_rejects_other_names(floatx_state):
    """AC-01 (REFAC-003 rule kept): set_floatx('float16') raises ValueError and keeps the setting."""
    B = floatx_state
    B.set_floatx('float32')
    with pytest.raises(ValueError):
        B.set_floatx('float16')
    assert B.floatx() == 'float32'


# ------------------------------------------------------------------ AC-02

SCALAR_FUNCTIONS = {
    'sqrt'   : math.sqrt,
    'exp'    : math.exp,
    'log'    : math.log,
    'square' : lambda v: v * v,
    'abs'    : abs,
    'tanh'   : math.tanh,
    'sign'   : lambda v: float((v > 0) - (v < 0)),
}


@pytest.mark.parametrize('arg', [2.0, 2], ids = ['float', 'int'])
@pytest.mark.parametrize('name', sorted(SCALAR_FUNCTIONS))
def test_ac02_python_number_in_python_float_out(B, name, arg):
    """AC-02: sqrt, exp, log, square, abs, tanh, sign of 2.0 and 2 are Python floats equal to math's."""
    result = getattr(B, name)(arg)
    assert type(result) is float, (name, type(result))
    assert abs(result - SCALAR_FUNCTIONS[name](arg)) <= 1e-12


@pytest.mark.parametrize('name', ['abs', 'sign', 'square', 'tanh', 'exp'])
def test_ac02_negative_and_zero_scalars(B, name):
    """AC-02: negative and zero Python numbers also give Python floats with the value of math's."""
    for arg in (-3.5, 0.0, -2):
        result = getattr(B, name)(arg)
        assert type(result) is float, (name, arg, type(result))
        assert abs(result - SCALAR_FUNCTIONS[name](arg)) <= 1e-12


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
@pytest.mark.parametrize('name', sorted(SCALAR_FUNCTIONS))
def test_ac02_arrays_keep_their_dtype(B, name, dtype):
    """AC-02 / section 4.1: given an array, the function keeps its dtype."""
    a = np.array([0.5, 1.5, 2.5], dtype = dtype)
    out = getattr(B, name)(a)
    assert out.dtype == np.dtype(dtype)


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_ac02_scalar_function_times_array_keeps_array_dtype(B, dtype):
    """AC-02: B.sqrt(2.0) * a is of the dtype of the array a."""
    a = np.ones((3, 2), dtype = dtype)
    assert (B.sqrt(2.0) * a).dtype == np.dtype(dtype)


# ------------------------------------------------------------------ AC-03

def float_inputs(dtype, seed = 4):
    rng = np.random.RandomState(seed)
    return rng.uniform(0.1, 0.9, (5, 4)).astype(dtype), rng.uniform(0.1, 0.9, (5, 4)).astype(dtype)


def activation_names():
    from ztlearn.activations import ActivationFunction
    return sorted(ActivationFunction._functions)


def objective_names():
    from ztlearn.objectives import ObjectiveFunction
    # FEAT-004 section 7: the two names of the sparse objective take integer labels with one axis fewer, so they are left out here (FEAT-004 AC-08 checks their float type)
    # FEAT-016: the two names of the masked sparse objective take integer labels with -1 for ignored positions, so they are left out here too (FEAT-016 AC-06 covers them)
    return sorted(n for n in ObjectiveFunction._functions if n not in ('sparse_categorical_crossentropy', 'scce', 'masked_sparse_categorical_crossentropy', 'masked_scce'))
    return sorted(n for n in ObjectiveFunction._functions if n not in ('sparse_categorical_crossentropy', 'scce'))   # the return below is kept, unchanged, for the lock
    return sorted(ObjectiveFunction._functions)


@pytest.mark.parametrize('floatx', ['float32', 'float64'])
@pytest.mark.parametrize('dtype', ['float32', 'float64'])
@pytest.mark.parametrize('name', activation_names())
def test_ac03_activation_keeps_float_type(floatx_state, name, dtype, floatx):
    """AC-03: forward and backward of each activation return the dtype of their float32 / float64 inputs."""
    from ztlearn.activations import ActivationFunction
    floatx_state.set_floatx(floatx)
    x, g = float_inputs(dtype)
    act  = ActivationFunction(name)
    out  = act.forward(x)
    assert out.dtype == np.dtype(dtype), ('forward', name, out.dtype)
    back = act.backward(x, g)
    assert back.dtype == np.dtype(dtype), ('backward', name, back.dtype)


@pytest.mark.parametrize('floatx', ['float32', 'float64'])
@pytest.mark.parametrize('dtype', ['float32', 'float64'])
@pytest.mark.parametrize('name', objective_names())
def test_ac03_objective_backward_keeps_float_type(floatx_state, name, dtype, floatx):
    """AC-03: backward of each objective returns the dtype of its float32 / float64 inputs."""
    from ztlearn.objectives import ObjectiveFunction
    floatx_state.set_floatx(floatx)
    p, t = float_inputs(dtype)
    t    = (t > 0.5).astype(dtype)
    out  = ObjectiveFunction(name).backward(p, t)
    assert out.dtype == np.dtype(dtype), (name, out.dtype)


# ------------------------------------------------------------------ AC-04

def initializer_names():
    from ztlearn.initializers import InitializeWeights
    return sorted(InitializeWeights._methods)


@pytest.mark.parametrize('floatx', ['float32', 'float64'])
@pytest.mark.parametrize('name', initializer_names())
def test_ac04_initializers_return_floatx(floatx_state, name, floatx):
    """AC-04: each initializer returns floatx() arrays under both settings (identity included)."""
    from ztlearn.initializers import InitializeWeights
    floatx_state.set_floatx(floatx)
    for shape in ((4, 4), (3,) if name != 'identity' else (4, 4)):
        out = InitializeWeights(name).initialize_weights(shape)
        assert out.dtype == np.dtype(floatx), (name, shape, out.dtype)


# ------------------------------------------------------------------ AC-05

def layer_cases():
    """ case id -> (list of layers built through Sequential, input array, forward_only) """
    from ztlearn.dl import layers as L
    rng = np.random.RandomState(3)
    img = rng.rand(3, 1, 6, 6).astype(np.float32)
    seq = rng.rand(2, 4, 5).astype(np.float32)
    vec = rng.randn(5, 4).astype(np.float32)

    # FEAT-014 section 7: CrossAttention and DecoderBlock take the pair [x, context]. PairOf is a small layer that holds one of them and gives it
    # [x, x], so that the case goes through Sequential like the others; the class is looked up when a case is built, not when the table is made.
    class PairOf(L.Layer):
        def __init__(self, name, *args):
            self.target, self.args, self.covers = name, args, (name,)

        def create_parameters(self):
            shape      = tuple(self.input_shape)
            self.inner = self.build_sublayer('inner', getattr(L, self.target)(*self.args), [shape, shape])

        def forward(self, inputs, training = False):
            return self.inner.forward([inputs, inputs], training)

        def backward(self, grad):
            grad_x, grad_context = self.inner.backward(grad)
            return grad_x + grad_context

    def pair_case(name, *args):
        # the layers of the case; none while the class does not exist (the guard only asks for the classes the package exports)
        return [L.Dense(4, input_shape = (4, 5)), PairOf(name, *args)] if hasattr(L, name) else []

    cases = {
        'Dense'                : (lambda: [L.Dense(3, activation = 'relu', input_shape = (4,))], vec, False),
        'Activation'           : (lambda: [L.Dense(3, input_shape = (4,)), L.Activation('tanh')], vec, False),
        'Dropout-Reshape-Flatten': (lambda: [L.Dense(6, input_shape = (4,)), L.Dropout(0.3), L.Reshape((2, 3)), L.Flatten()], vec, False),
        'Conv2D'               : (lambda: [L.Conv2D(filters = 2, kernel_size = (3, 3), padding = 'same', input_shape = (1, 6, 6))], img, False),
        'UpSampling2D'         : (lambda: [L.Conv2D(filters = 2, kernel_size = (3, 3), padding = 'same', input_shape = (1, 6, 6)),
                                           L.UpSampling2D(size = (2, 2))], img, False),
        'MaxPooling2D'         : (lambda: [L.Conv2D(filters = 2, kernel_size = (3, 3), padding = 'same', input_shape = (1, 6, 6)),
                                           L.MaxPooling2D(pool_size = (2, 2))], img, False),
        'AveragePool2D'        : (lambda: [L.Conv2D(filters = 2, kernel_size = (3, 3), padding = 'same', input_shape = (1, 6, 6)),
                                           L.AveragePool2D(pool_size = (2, 2))], img, False),
        'ConvLoop2D'           : (lambda: [L.ConvLoop2D(filters = 2, kernel_size = (3, 3), input_shape = (1, 6, 6))], img, False),
        'ConvToeplitzMat'      : (lambda: [L.ConvToeplitzMat(filters = 2, kernel_size = (3, 3), input_shape = (1, 6, 6))], img, True),
        'Embedding'            : (lambda: [L.Embedding(10, 4, input_length = 5), L.Flatten()],
                                  rng.randint(0, 10, (3, 5)).astype(np.float32), False),
        'BatchNormalization-1d': (lambda: [L.Dense(4, input_shape = (4,)), L.BatchNormalization()], vec, False),
        'BatchNormalization-3d': (lambda: [L.Conv2D(filters = 2, kernel_size = (3, 3), padding = 'same', input_shape = (1, 6, 6)),
                                           L.BatchNormalization()], img, False),
        'LayerNormalization1D' : (lambda: [L.Dense(4, input_shape = (4,)), L.LayerNormalization1D()], vec, False),
        'RNN'                  : (lambda: [L.RNN(3, input_shape = (4, 5))], seq, False),
        'GRU'                  : (lambda: [L.GRU(3, input_shape = (4, 5))], seq, False),
        'LSTM'                 : (lambda: [L.LSTM(3, input_shape = (4, 5))], seq, False),
        'Stack'                : (lambda: [L.Stack(L.Dense(5, activation = 'relu'), L.Dense(3), input_shape = (4,))], vec, False),
        'Residual'             : (lambda: [L.Residual(L.Dense(4, activation = 'relu'), L.Dense(4), input_shape = (4,))], vec, False),
        'LayerNormalization'   : (lambda: [L.Dense(4, input_shape = (4,)), L.LayerNormalization()], vec, False),
        'RMSNorm'              : (lambda: [L.Dense(4, input_shape = (4,)), L.RMSNorm()], vec, False),
        # FEAT-005 section 7: a float32 case for each attention layer (Dense on (4, 5) sequences gives the (4, 4) input they need)
        'Attention'            : (lambda: [L.Dense(4, input_shape = (4, 5)), L.Attention(causal = True)], seq, False),
        'MultiHeadAttention'   : (lambda: [L.Dense(4, input_shape = (4, 5)), L.MultiHeadAttention(2)], seq, False),
        # FEAT-006 section 7: a float32 case for each of the four transformer layers (Dense on (4, 5) sequences gives the (4, 4) input they need)
        'FeedForward'          : (lambda: [L.Dense(4, input_shape = (4, 5)), L.FeedForward()], seq, False),
        'TransformerBlock'     : (lambda: [L.Dense(4, input_shape = (4, 5)), L.TransformerBlock(2, causal = True)], seq, False),
        'PositionalEmbedding'  : (lambda: [L.Dense(4, input_shape = (4, 5)), L.PositionalEmbedding()], seq, False),
        'PositionalEncoding'   : (lambda: [L.Dense(4, input_shape = (4, 5)), L.PositionalEncoding()], seq, False),
        # FEAT-009 section 7: a float32 case for MixtureOfExperts (top_k = 2 of 3 experts)
        'MixtureOfExperts'     : (lambda: [L.Dense(4, input_shape = (4, 5)), L.MixtureOfExperts(3, top_k = 2)], seq, False),
        # FEAT-011 section 7: a float32 case for TiedDense (an Embedding followed by a TiedDense that uses it)
        'TiedDense'            : (lambda: (lambda e: [e, L.TiedDense(e)])(L.Embedding(10, 4, input_length = 5)),
                                  rng.randint(0, 10, (3, 5)).astype(np.float32), False),
        # FEAT-014 section 7: a float32 case for each two-input layer (held by PairOf, which gives it [x, x]; Dense on (4, 5) sequences gives the (4, 4) input)
        'CrossAttention'       : (lambda: pair_case('CrossAttention', 2), seq, False),
        'DecoderBlock'         : (lambda: pair_case('DecoderBlock', 2), seq, False),
        # FEAT-015 section 7: a float32 case for EncoderDecoder (tokens: 3 source and 3 target positions, whole numbers in a float32 array); none while the class does not exist
        'EncoderDecoder'       : (lambda: [L.EncoderDecoder(6, 6, 3, 4, 1, 2, input_shape = (6,))] if hasattr(L, 'EncoderDecoder') else [],
                                  rng.randint(0, 6, (3, 6)).astype(np.float32), False),
    }
    return cases


LAYER_CASES = layer_cases


def exported_layer_classes():
    from ztlearn.dl import layers as L
    from ztlearn.dl.layers import Layer
    return sorted(n for n, c in inspect.getmembers(L, inspect.isclass)
                  if issubclass(c, Layer) and c is not Layer)


def test_ac05_every_exported_layer_class_has_a_case():
    """AC-05: the cases below cover each layer class exported by ztlearn.dl.layers."""
    covered = set()
    for factory, _, _ in layer_cases().values():
        covered |= {type(l).__name__ for l in factory()}
        covered |= {n for l in factory() for n in getattr(l, 'covers', ())}   # FEAT-014 section 7: PairOf names the two-input layer it holds
    missing = [n for n in exported_layer_classes() if n not in covered]
    assert not missing, missing


@pytest.mark.parametrize('case', sorted(layer_cases()))
def test_ac05_layers_keep_float32_under_float32(float32_mode, case):
    """AC-05: every parameter is float32; forward on float32 input returns float32; after backward every
    parameter gradient and the returned input gradient are float32."""
    from ztlearn.dl.models import Sequential
    factory, x, forward_only = layer_cases()[case]
    model = Sequential(init_method = 'he_uniform')
    for layer in factory():
        model.add(layer)
    for p in model.parameters():
        assert p.value.dtype == F32, (case, p.name, p.value.dtype)

    # forward layer by layer, so that each layer is called with a float32 input
    outputs, signal = [], x
    for layer in model.layers:
        signal = layer.forward(signal, True)
        assert signal.dtype == F32, (case, type(layer).__name__, 'forward', signal.dtype)
        outputs.append(signal)
    if forward_only:
        return

    grad = np.ones(signal.shape, dtype = np.float32)
    for layer in reversed(model.layers):
        grad = layer.backward(grad)
        if grad is not None:
            assert np.asarray(grad).dtype == F32, (case, type(layer).__name__, 'input gradient', np.asarray(grad).dtype)
        for p in layer.parameters():
            if p.trainable:
                assert p.grad is not None and p.grad.dtype == F32, (case, p.name, 'grad')
    for p in model.parameters():
        assert p.value.dtype == F32


# ------------------------------------------------------------------ AC-06 / AC-07

def label_variants():
    return ['float64', 'int64', 'bool']


def as_label(y, kind):
    return y.astype(kind) if kind != 'float64' else y.copy()


@pytest.mark.parametrize('label_kind', label_variants())
@pytest.mark.parametrize('optimizer_name', sorted(__import__('ztlearn.optimizers', fromlist = ['x']).OptimizationFunction._optimizers))
@pytest.mark.parametrize('kind', common.MODEL_KINDS)
def test_ac06_float64_data_float32_model(float32_mode, kind, optimizer_name, label_kind):
    """AC-06: under float32, float64 inputs with float64 / integer / boolean labels: after 3 train_on_batch
    calls every parameter is float32, predict is float32, loss and accuracy are finite Python floats,
    and the caller's arrays are bit-for-bit unchanged."""
    model = common.MAKERS[kind](optimizer_name)
    x, y  = common.make_data(kind)
    y     = as_label(y, label_kind)
    x_before, y_before = x.copy(), y.copy()
    for i in range(3):
        loss, acc = model.train_on_batch(x, y, epoch_num = i, batch_num = i + 1, batch_size = len(x))
        assert isinstance(loss, float) and isinstance(acc, float), (type(loss), type(acc))
        assert math.isfinite(loss) and math.isfinite(acc)
    for p in model.parameters():
        assert p.value.dtype == F32, (p.name, p.value.dtype)
        assert np.all(np.isfinite(p.value))
    pred = model.predict(x)
    assert pred.dtype == F32 and np.all(np.isfinite(pred))
    loss, acc = model.test_on_batch(x, y)
    assert isinstance(loss, float) and isinstance(acc, float)
    assert x.dtype == x_before.dtype and np.array_equal(x, x_before)
    assert y.dtype == y_before.dtype and np.array_equal(y, y_before)


@pytest.mark.parametrize('kind', common.MODEL_KINDS)
def test_ac06_caller_arrays_are_not_written_by_predict(float32_mode, kind):
    """AC-06: predict leaves the caller's float64 input as it was."""
    model = common.MAKERS[kind]()
    x, _  = common.make_data(kind)
    before = x.copy()
    out = model.predict(x)
    assert out.dtype == F32
    assert x.dtype == F64 and np.array_equal(x, before)


@pytest.mark.parametrize('optimizer_name', ['sgd', 'adam'])
@pytest.mark.parametrize('kind', common.MODEL_KINDS)
def test_ac07_float64_setting_gives_float64_throughout(floatx_state, kind, optimizer_name):
    """AC-07: after set_floatx('float64') the same models have float64 parameters and predictions."""
    floatx_state.set_floatx('float64')
    model = common.MAKERS[kind](optimizer_name)
    x, y  = common.make_data(kind)
    assert all(p.value.dtype == F64 for p in model.parameters())
    for i in range(3):
        loss, acc = model.train_on_batch(x.astype(np.float32), y.astype(np.float32), epoch_num = i)
        assert isinstance(loss, float) and math.isfinite(loss)
    assert all(p.value.dtype == F64 for p in model.parameters())
    assert model.predict(x).dtype == F64
    assert model.predict(x.astype(np.float32)).dtype == F64     # the trainer converts to floatx


# ------------------------------------------------------------------ AC-08

def regression_cases():
    from ztlearn.ml import regression as R
    from ztlearn.optimizers import register_opt
    opt  = lambda: register_opt(optimizer_name = 'adam', lr = 0.05)
    rng  = np.random.RandomState(0)
    x    = rng.randn(30, 2)
    yr   = x @ np.array([1.0, -2.0]) + 0.3
    yc   = (x[:, 0] + x[:, 1] > 0).astype(np.float64)
    poly_name = [n for n in ('PolynomialRegression',) if hasattr(R, n)][0]
    elastic   = [n for n in dir(R) if n.startswith('Elastic') and isinstance(getattr(R, n), type)][0]
    from ztlearn.ml.classification import Perceptron
    return {
        'LinearRegression'     : (lambda: R.LinearRegression(epochs = 20, optimizer = opt()), x, yr),
        poly_name              : (lambda: getattr(R, poly_name)(degree = 2, epochs = 20, optimizer = opt()), x[:, :1], yr),
        elastic                : (lambda: getattr(R, elastic)(degree = 2, epochs = 20, optimizer = opt()), x[:, :1], yr),
        'LogisticRegression'   : (lambda: R.LogisticRegression(epochs = 20, optimizer = opt()), x, yc),
        'Perceptron'           : (lambda: Perceptron(epochs = 20, optimizer = opt()), x, np.eye(2)[yc.astype(int)]),
    }


@pytest.mark.parametrize('case', sorted(regression_cases()))
def test_ac08_estimators_return_finite_float32(float32_mode, case):
    """AC-08: under float32 with float64 data, fit then predict returns a finite float32 array."""
    factory, x, y = regression_cases()[case]
    x_before, y_before = x.copy(), y.copy()
    model = factory()
    model.fit(x, y)
    pred = model.predict(x)
    assert isinstance(pred, np.ndarray) and pred.dtype == F32, pred.dtype
    assert np.all(np.isfinite(pred))
    assert np.array_equal(x, x_before) and np.array_equal(y, y_before) and x.dtype == F64


def test_ac08_estimators_in_float64_setting_give_float64(floatx_state):
    """AC-08 (float64 setting): the same estimators return float64 predictions."""
    floatx_state.set_floatx('float64')
    for name, (factory, x, y) in regression_cases().items():
        model = factory()
        model.fit(x.astype(np.float32), y.astype(np.float32))
        assert model.predict(x.astype(np.float32)).dtype == F64, name
