# -*- coding: utf-8 -*-
"""REFAC-002 acceptance tests: Parameter and layers (AC-01 .. AC-06, AC-13 .. AC-18)."""

import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]

_spec = importlib.util.spec_from_file_location('refac002_helpers', str(HERE / 'helpers.py'))
H     = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)

from ztlearn.dl import layers as L

from ztlearn import backend as B
PARAM_CASES = [c for c in H.LAYER_CASES]
REMOVED     = ['prep_layer', 'pass_forward', 'pass_backward', 'layer_parameters', 'weight_optimizer']


def built(case, seed = 11):
    factory, shape, *_ = H.LAYER_CASES[case]
    return H.build(factory(), shape, seed = seed)


# ------------------------------------------------------------------ AC-01

def test_ac01_parameter_attributes_and_defaults():
    """AC-01: Parameter exposes value, grad (None), name, trainable (default True)."""
    from ztlearn.parameter import Parameter
    v = np.ones((2, 3))
    p = Parameter(v, 'dense_2/weights')
    assert p.value is v and p.grad is None
    assert p.name == 'dense_2/weights'
    assert p.trainable is True
    assert Parameter(v, 'x', trainable = False).trainable is False


def test_ac01_parameter_reexported_from_layers():
    """AC-01: ztlearn.dl.layers re-exports the same Parameter class."""
    from ztlearn.parameter import Parameter
    assert L.Parameter is Parameter


# ------------------------------------------------------------------ AC-02

@pytest.mark.parametrize('case', PARAM_CASES)
def test_ac02_parameters_names_and_order(case):
    """AC-02: parameters() has the table's short names in order, named '<layer.name>/<short>'."""
    layer = built(case)
    cls   = H.LAYER_CASES[case][5]
    shorts = H.PARAM_NAMES[cls]
    params = layer.parameters()
    assert len(params) == len(shorts)
    prefix = cls.lower()
    for p, short in zip(params, shorts):
        assert p.name == '{}/{}'.format(layer.name, short)
        assert getattr(layer, short) is p
        assert p.grad is None
    assert layer.name == prefix
    assert layer.parameters()[0] is params[0]    # same objects on every call


def test_ac02_name_is_read_at_build_time():
    """AC-02: parameter names use layer.name at build time."""
    d = L.Dense(3, input_shape = (4,))
    d.name = 'my_dense'
    d.build()
    assert [p.name for p in d.parameters()] == ['my_dense/weights', 'my_dense/bias']


def test_ac02_dense_example_from_spec_section_5():
    """AC-02: Dense(3, input_shape=(4,)).build() -> shapes (4,3) and (1,3), grad None."""
    d = L.Dense(3, input_shape = (4,))
    d.build()
    w, b = d.parameters()
    assert (w.name, b.name) == ('dense/weights', 'dense/bias')
    assert w.value.shape == (4, 3) and b.value.shape == (1, 3)
    assert w.grad is None and b.grad is None


@pytest.mark.parametrize('factory,shape', [
    (lambda: L.Activation('tanh'),                (4,)),
    (lambda: L.Dropout(0.5),                      (4,)),
    (lambda: L.Flatten(),                         (2, 3, 3)),
    (lambda: L.Reshape((6,)),                     (2, 3)),
    (lambda: L.UpSampling2D(size = (2, 2)),       (2, 3, 3)),
    (lambda: L.MaxPooling2D(pool_size = (2, 2)),  (2, 4, 4)),
    (lambda: L.AveragePool2D(pool_size = (2, 2)), (2, 4, 4)),
], ids = ['Activation', 'Dropout', 'Flatten', 'Reshape', 'UpSampling2D', 'MaxPooling2D', 'AveragePool2D'])
def test_ac02_parameterless_layers_return_empty_list(factory, shape):
    """AC-02: layers without parameters return []."""
    layer = factory()
    layer.build(shape)
    assert layer.parameters() == []


def test_ac02_gru_has_no_states_arrays():
    """AC-02: GRU has no W_states or b_states."""
    g = L.GRU(3, activation = 'tanh')
    g.weight_initializer = 'he_uniform'
    g.build((3, 4))
    assert not hasattr(g, 'W_states') and not hasattr(g, 'b_states')
    assert all('states' not in p.name for p in g.parameters())


# ------------------------------------------------------------------ AC-03

ALL_LAYER_CLASSES = [L.Dense, L.Dropout, L.Flatten, L.Reshape, L.Activation, L.UpSampling2D,
                     L.Embedding, L.MaxPooling2D, L.AveragePool2D, L.Conv2D, L.ConvLoop2D,
                     L.ConvToeplitzMat, L.BatchNormalization, L.LayerNormalization1D,
                     L.RNN, L.GRU, L.LSTM, L.Layer]


@pytest.mark.parametrize('cls', ALL_LAYER_CLASSES, ids = lambda c: c.__name__)
def test_ac03_old_layer_names_removed(cls):
    """AC-03: no layer class has the old contract names."""
    for name in REMOVED:
        assert not hasattr(cls, name), '{}.{} still exists'.format(cls.__name__, name)
    for name in ('build', 'forward', 'backward', 'parameters'):
        assert hasattr(cls, name)


def test_ac03_optimizers_have_no_update():
    """AC-03: no optimizer class has update; Sequential has no backward_pass or append_layer."""
    from ztlearn import optimizers as O
    from ztlearn.dl.models import Sequential
    classes = [O.Optimizer] + list(O.OptimizationFunction._optimizers.values())
    for c in classes:
        assert not hasattr(c, 'update'), c.__name__
        assert hasattr(c, 'step'), c.__name__
    assert not hasattr(Sequential, 'backward_pass')
    assert not hasattr(Sequential, 'append_layer')


@pytest.mark.parametrize('factory', [
    lambda: L.Dense(3), lambda: L.RNN(3, activation = 'tanh'), lambda: L.GRU(3, activation = 'tanh'),
    lambda: L.LSTM(3, activation = 'tanh'), lambda: L.LayerNormalization1D(), lambda: L.BatchNormalization(),
    lambda: L.Flatten(), lambda: L.Activation('tanh')],
    ids = ['Dense', 'RNN', 'GRU', 'LSTM', 'LayerNormalization1D', 'BatchNormalization', 'Flatten', 'Activation'])
def test_ac03_build_without_shape_raises_value_error(factory):
    """AC-03: build(None) on a layer constructed without input_shape raises ValueError."""
    with pytest.raises(ValueError):
        factory().build(None)
    with pytest.raises(ValueError):
        factory().build()


# ------------------------------------------------------------------ AC-04

@pytest.mark.parametrize('case', PARAM_CASES)
def test_ac04_backward_sets_grads_and_keeps_values(case):
    """AC-04: grad has value's shape; value bit-identical after backward."""
    layer = built(case)
    x     = H.make_inputs(case)
    out   = layer.forward(x, True)
    G     = 0.3 * np.random.RandomState(5).uniform(-1, 1, out.shape)
    before = [p.value.copy() for p in layer.parameters()]
    layer.backward(G)
    for p, b in zip(layer.parameters(), before):
        assert p.grad is not None, p.name
        assert p.grad.shape == p.value.shape, p.name
        assert np.array_equal(p.value, b), '{} value changed by backward'.format(p.name)


# ------------------------------------------------------------------ AC-05

@pytest.mark.parametrize('case', ['Dense', 'Conv2D'])
def test_ac05_frozen_layer_returns_same_input_gradient(case):
    """AC-05: frozen layer returns the same input gradient; trainable flag reaches parameters."""
    layer = built(case)
    x     = H.make_inputs(case)
    out   = layer.forward(x, True)
    G     = np.random.RandomState(8).uniform(-1, 1, out.shape)
    dx_train = np.array(layer.backward(G))
    layer.trainable = False
    assert layer.trainable is False
    assert all(p.trainable is False for p in layer.parameters())
    layer.forward(x, True)
    dx_frozen = np.array(layer.backward(G))
    assert np.array_equal(dx_train, dx_frozen)
    layer.trainable = True
    assert all(p.trainable is True for p in layer.parameters())


# ------------------------------------------------------------------ AC-06

def test_ac06_layers_do_not_touch_optimizers():
    """AC-06: no layer file imports ztlearn.optimizers or mentions OptimizationFunction."""
    files = list((ROOT / 'ztlearn' / 'dl' / 'layers').rglob('*.py'))
    assert files
    bad = []
    for f in files:
        text = f.read_text()
        if 'OptimizationFunction' in text or re.search(r'(from|import)\s+[\w\.]*optimizers', text):
            bad.append(str(f))
    assert not bad, bad


def test_ac06_no_random_seed_in_library():
    """AC-06: no file under ztlearn/ contains random.seed(."""
    bad = [str(f) for f in (ROOT / 'ztlearn').rglob('*.py') if 'random.seed(' in f.read_text()]
    assert not bad, bad


# ------------------------------------------------------------------ AC-13

def test_ac13_dropout_inference_is_identity():
    """AC-13: Dropout.forward(training=False) returns its input unchanged."""
    d = L.Dropout(0.5)
    d.build((6,))
    x = np.random.RandomState(0).randn(4, 6)
    assert np.array_equal(d.forward(x, training = False), x)


def test_ac13_dropout_training_mask_and_backward():
    """AC-13: training mask is zeros and 1/(1-drop); backward multiplies by the same mask."""
    d = L.Dropout(0.5)
    d.build((50,))
    x = np.random.RandomState(0).uniform(1.0, 2.0, (20, 50))
    B.seed(3)
    out  = d.forward(x, training = True)
    mask = out / x
    assert np.all(np.isclose(mask, 0.0) | np.isclose(mask, 2.0))
    assert np.any(np.isclose(mask, 0.0)) and np.any(np.isclose(mask, 2.0))
    G = np.random.RandomState(1).randn(*x.shape)
    assert np.allclose(d.backward(G), G * mask)


def test_ac13_upsampling_forward_and_block_sum_backward():
    """AC-13: UpSampling2D backward sums the gradient over each h_scale x w_scale block."""
    u = L.UpSampling2D(size = (2, 2))
    u.build((1, 2, 2))
    x = np.arange(4.0).reshape(1, 1, 2, 2)
    out = u.forward(x, True)
    assert out.shape == (1, 1, 4, 4)
    G  = np.arange(16.0).reshape(1, 1, 4, 4)
    dx = u.backward(G)
    assert np.array_equal(dx, np.array([[[[10., 18.], [42., 50.]]]]))


def test_ac13_upsampling_non_square_scale():
    """AC-13: block sums for size (2, 3)."""
    u = L.UpSampling2D(size = (2, 3))
    u.build((1, 2, 2))
    out = u.forward(np.arange(4.0).reshape(1, 1, 2, 2), True)
    assert out.shape == (1, 1, 4, 6)
    G  = np.arange(24.0).reshape(1, 1, 4, 6)
    dx = u.backward(G)
    assert np.array_equal(dx, np.array([[[[24., 42.], [96., 114.]]]]))


def test_ac13_conv2d_shapes_unchanged_by_forward():
    """AC-13: Conv2D input_shape and output_shape are the same before and after forward."""
    c = built('Conv2D')
    in0, out0 = c.input_shape, c.output_shape
    out = c.forward(H.make_inputs('Conv2D'), True)
    assert c.input_shape == in0 == (2, 5, 5)
    assert c.output_shape == out0
    assert out.shape == (2,) + tuple(out0)
    c.forward(H.make_inputs('Conv2D'), False)
    assert c.input_shape == in0 and c.output_shape == out0


# ------------------------------------------------------------------ AC-14

def test_ac14_batchnorm_3d_parameter_shapes_and_normalisation():
    """AC-14: (C,H,W) -> gamma/beta (C,), 2*C parameters, per-channel zero mean unit variance."""
    bn = L.BatchNormalization()
    bn.weight_initializer = 'he_uniform'
    bn.build((4, 3, 3))
    assert bn.gamma.value.shape == (4,) and bn.beta.value.shape == (4,)
    assert sum(p.value.size for p in bn.parameters()) == 8
    rng = np.random.RandomState(2)
    x   = 2.0 * rng.randn(6, 4, 3, 3) + rng.uniform(-3, 3, (1, 4, 1, 1))
    bn.gamma.value[...] = 1.0
    bn.beta.value[...]  = 0.0
    out = bn.forward(x, True)
    assert out.shape == x.shape
    m = out.mean(axis = (0, 2, 3))
    v = out.var(axis = (0, 2, 3))
    assert np.allclose(m, 0.0, atol = 1e-9)
    assert np.allclose(v, 1.0, atol = 0.01)   # eps-induced deviation only


def test_ac14_batchnorm_1d_parameter_count():
    """AC-14: on (D,) there are 2*D parameters and statistics over the batch axis."""
    bn = L.BatchNormalization()
    bn.weight_initializer = 'he_uniform'
    bn.build((5,))
    assert sum(p.value.size for p in bn.parameters()) == 10
    assert len(bn.parameters()) == 2
    bn.gamma.value[...] = 1.0
    bn.beta.value[...]  = 0.0
    x   = 3.0 * np.random.RandomState(4).randn(8, 5) + 1.5
    out = bn.forward(x, True)
    assert np.allclose(out.mean(axis = 0), 0.0, atol = 1e-9)
    assert np.allclose(out.var(axis = 0), 1.0, atol = 0.01)


def test_ac14_batchnorm_inference_uses_running_statistics():
    """AC-14: inference does not depend on the batch it is given."""
    bn = L.BatchNormalization()
    bn.weight_initializer = 'he_uniform'
    bn.build((3, 2, 2))
    rng = np.random.RandomState(6)
    for _ in range(30):
        bn.forward(rng.randn(8, 3, 2, 2) * 2 + 5, True)
    batch = rng.randn(4, 3, 2, 2)
    full  = bn.forward(batch, False)
    single = bn.forward(batch[1:2], False)
    assert np.allclose(full[1:2], single)
    assert not np.allclose(full, bn.forward(batch, True))
    assert len(bn.parameters()) == 2   # running statistics are not parameters


@pytest.mark.parametrize('case', ['BatchNormalization-1d', 'BatchNormalization-3d'])
def test_ac14_batchnorm_gradients_match_finite_differences(case):
    """AC-14: input, gamma and beta gradients match finite differences."""
    layer = built(case)
    assert H.check_layer_gradients(layer, H.make_inputs(case)) == []


# ------------------------------------------------------------------ AC-15

@pytest.mark.parametrize('padding', ['same', 'valid'])
def test_ac15_convloop2d_equals_conv2d(padding):
    """AC-15: ConvLoop2D equals Conv2D within 1e-10 (output and all gradients)."""
    kwargs = dict(filters = 3, kernel_size = (3, 3), padding = padding, strides = (1, 1), input_shape = (2, 6, 6))
    a = L.Conv2D(**kwargs)
    b = L.ConvLoop2D(**kwargs)
    H.build(a, (2, 6, 6), seed = 4)
    H.build(b, (2, 6, 6), seed = 9)
    assert a.weights.value.shape == b.weights.value.shape
    b.weights.value[...] = a.weights.value
    b.bias.value[...]    = a.bias.value
    x  = np.random.RandomState(1).randn(3, 2, 6, 6)
    oa = a.forward(x, True)
    ob = b.forward(x, True)
    assert oa.shape == ob.shape
    assert np.allclose(oa, ob, rtol = 0, atol = 1e-10)
    G  = np.random.RandomState(2).randn(*oa.shape)
    da = a.backward(G)
    db = b.backward(G)
    assert np.allclose(da, db, rtol = 0, atol = 1e-10)
    assert np.allclose(a.weights.grad, b.weights.grad, rtol = 0, atol = 1e-10)
    assert np.allclose(a.bias.grad, b.bias.grad, rtol = 0, atol = 1e-10)


# ------------------------------------------------------------------ AC-16

def test_ac16_embedding_gradient_shape_and_finite_differences():
    """AC-16: weights.grad has shape (input_dim, output_dim) and matches finite differences."""
    layer = built('Embedding')
    x     = H.make_inputs('Embedding')
    probs = H.check_layer_gradients(layer, x, check_input = False)
    assert probs == []
    layer.forward(x, True)
    layer.backward(np.ones((x.shape[0], 4, 3)))
    assert layer.weights.grad.shape == (5, 3)


def test_ac16_embedding_repeated_index_sums_gradients():
    """AC-16: a row used twice receives the sum of both gradients."""
    layer = built('Embedding')
    x     = np.array([[1, 1, 2, 3]])
    out   = layer.forward(x, True)
    assert out.shape == (1, 4, 3)
    G = np.random.RandomState(3).randn(*out.shape)
    layer.backward(G)
    expected = np.zeros((5, 3))
    expected[1] = G[0, 0] + G[0, 1]
    expected[2] = G[0, 2]
    expected[3] = G[0, 3]
    assert np.allclose(layer.weights.grad, expected)


# ------------------------------------------------------------------ AC-17

@pytest.mark.parametrize('case', ['RNN', 'GRU', 'LSTM'])
def test_ac17_hidden_state_reaches_last_step(case):
    """AC-17: changing only the input at time step 0 changes the output at the last step."""
    layer = built(case)
    x  = H.make_inputs(case)
    x2 = x.copy()
    x2[:, 0, :] += 0.7
    o1 = layer.forward(x, False)
    o2 = layer.forward(x2, False)
    assert not np.allclose(o1[:, -1], o2[:, -1], atol = 1e-8)


@pytest.mark.parametrize('case', ['RNN', 'GRU', 'LSTM'])
def test_ac17_gradients_match_finite_differences(case):
    """AC-17: input and every parameter gradient match finite differences (seq len 3 <= bptt 5)."""
    layer = built(case)
    assert H.check_layer_gradients(layer, H.make_inputs(case), grad_scale = 0.3) == []


@pytest.mark.parametrize('case', ['RNN', 'GRU', 'LSTM'])
def test_ac17_no_dead_parameter(case):
    """AC-17: no parameter gradient is identically zero for random inputs."""
    layer = built(case)
    x   = H.make_inputs(case)
    out = layer.forward(x, True)
    layer.backward(0.3 * np.random.RandomState(7).uniform(-1, 1, out.shape))
    for p in layer.parameters():
        assert p.grad is not None and np.any(p.grad != 0), p.name


@pytest.mark.parametrize('case', ['Dense', 'Conv2D', 'ConvLoop2D', 'Embedding', 'BatchNormalization-3d', 'LayerNormalization1D'])
def test_ac17_no_dead_parameter_other_layers(case):
    """All parametric layers: no dead parameter (section 4.3 last row)."""
    layer = built(case)
    x   = H.make_inputs(case)
    out = layer.forward(x, True)
    layer.backward(np.random.RandomState(7).uniform(-1, 1, out.shape))
    for p in layer.parameters():
        assert p.grad is not None and np.any(p.grad != 0), p.name


# ------------------------------------------------------------------ AC-18

def test_ac18_layernorm_gradients_match_finite_differences():
    """AC-18: LayerNormalization1D input, gamma and beta gradients match finite differences."""
    layer = built('LayerNormalization1D')
    assert H.check_layer_gradients(layer, H.make_inputs('LayerNormalization1D')) == []


# ------------------------------------------------------------------ generic extras (section 4.2)

@pytest.mark.parametrize('case', ['Dense', 'Conv2D', 'ConvLoop2D'])
def test_ac04_gradients_match_finite_differences_dense_conv(case):
    """AC-04 (supporting): Dense, Conv2D and ConvLoop2D gradients match finite differences."""
    layer = built(case)
    assert H.check_layer_gradients(layer, H.make_inputs(case)) == []
