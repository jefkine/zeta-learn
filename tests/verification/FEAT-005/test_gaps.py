"""Verifier gap tests for FEAT-005 (numpy backend, float64 unless stated)."""
import warnings

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.dl.layers import Attention, MultiHeadAttention, Dense, Residual, Stack, LayerNormalization
from ztlearn.dl.models import Sequential


@pytest.fixture(autouse = True)
def f64():
    old = B.floatx()
    B.set_floatx('float64')
    yield
    B.set_floatx(old)


def built(layer, shape):
    layer.build(shape)
    return layer


def fd_check(layer, x, eps = 1e-6):
    r = np.random.RandomState(1).randn(*layer.forward(x).shape)
    layer.forward(x)
    gx = layer.backward(r)
    num = np.zeros_like(x)
    it = np.nditer(x, flags = ['multi_index'])
    for _ in it:
        i = it.multi_index
        xp = x.copy(); xp[i] += eps
        xm = x.copy(); xm[i] -= eps
        num[i] = ((layer.forward(xp) * r).sum() - (layer.forward(xm) * r).sum()) / (2 * eps)
    return np.abs(np.asarray(gx) - num).max()


def test_dense_rank5_forward_backward():
    d = built(Dense(3), (2, 2, 2, 4))
    x = np.random.RandomState(0).randn(2, 2, 2, 2, 4)
    y = d.forward(x)
    assert y.shape == (2, 2, 2, 2, 3)
    assert np.allclose(y, x @ d.weights.value + d.bias.value)
    assert fd_check(d, x) < 1e-6
    g = np.ones_like(y)
    d.forward(x); d.backward(g)
    assert np.allclose(d.weights.grad, x.reshape(-1, 4).T @ g.reshape(-1, 3))
    assert np.allclose(d.bias.grad, g.reshape(-1, 3).sum(0, keepdims = True))


def test_dense_batch_of_one_and_t1():
    d = built(Dense(3), (1, 4))
    x = np.random.RandomState(0).randn(1, 1, 4)
    assert fd_check(d, x) < 1e-6
    d2 = built(Dense(3), (4,))
    x2 = np.random.RandomState(0).randn(1, 4)
    assert fd_check(d2, x2) < 1e-6


def test_dense_2d_after_3d_pass_uses_current_input():
    d = built(Dense(3), (4,))
    d.forward(np.ones((2, 5, 4)))
    d.forward(np.ones((2, 4)))
    d.backward(np.ones((2, 3)))
    assert d.weights.grad.shape == (4, 3)


def test_units_not_d_in_residual_fails_clearly():
    m = Sequential(init_method = 'he_uniform')
    m.add(Dense(8, input_shape = (5, 8)))
    with pytest.raises(Exception):
        m.add(Residual(Attention(units = 4)))
        x = np.random.RandomState(0).randn(2, 5, 8)
        out = m.forward(x)
        # if it did not raise, the result must not be silently a broadcast of a wrong shape
        assert out.shape[-1] == 8


@pytest.mark.parametrize('cls_args', [(Attention, {}), (MultiHeadAttention, {'num_heads': 4})])
def test_heads_equal_D_and_fd(cls_args):
    cls, kw = cls_args
    if cls is MultiHeadAttention:
        kw = {'num_heads': 4}
    layer = built(cls(causal = True, **kw), (3, 4))
    x = np.random.RandomState(2).randn(2, 3, 4)
    assert fd_check(layer, x) < 1e-6


def test_D1_attention():
    layer = built(Attention(), (3, 1))
    x = np.random.RandomState(2).randn(2, 3, 1)
    assert fd_check(layer, x) < 1e-6


def test_long_sequence_rows_sum_to_one_and_mask_exact():
    layer = built(Attention(causal = True), (4, 8))
    x = np.random.RandomState(3).randn(1, 600, 8)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        layer.forward(x)
    w = layer.attention_weights
    assert np.allclose(w.sum(-1), 1.0, atol = 1e-12)
    assert (np.triu(w[0], 1) == 0).all()


def test_float32_extreme_scores_finite():
    B.set_floatx('float32')
    for layer in (built(Attention(causal = True), (4, 8)), built(MultiHeadAttention(2, causal = True), (4, 8))):
        x = (np.random.RandomState(3).randn(2, 5, 8) * 1e3).astype('float32')
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            y = layer.forward(x)
            g = layer.backward(np.ones_like(y))
        assert np.isfinite(np.asarray(y)).all() and np.isfinite(np.asarray(g)).all()
        assert np.asarray(layer.attention_weights).dtype == np.float32
        for p in layer.parameters():
            assert np.isfinite(np.asarray(p.grad)).all()


def test_attention_weights_mutation_aliasing():
    """Observation: does mutating attention_weights corrupt the next backward?"""
    layer = built(Attention(), (3, 4))
    x = np.random.RandomState(2).randn(1, 3, 4)
    y = layer.forward(x)
    g = np.ones_like(y)
    ref = np.array(layer.backward(g))
    layer.forward(x)
    layer.attention_weights[...] = 0.0
    after = np.array(layer.backward(g))
    assert np.allclose(ref, after), 'attention_weights aliases the array used by backward'


def test_rebuild_with_other_D():
    layer = Attention()
    layer.build((3, 4))
    layer.build((3, 6))
    x = np.random.RandomState(2).randn(2, 3, 6)
    assert layer.forward(x).shape == (2, 3, 6)
    assert fd_check(layer, x) < 1e-6
    assert all(p.value.shape[0] in (6, 1) for p in layer.parameters())


def test_layer_reused_in_two_models_is_flagged_or_works():
    layer = MultiHeadAttention(2)
    m1 = Sequential(init_method = 'he_uniform')
    m1.add(Dense(4, input_shape = (3, 4)))
    m1.add(layer)
    m2 = Sequential(init_method = 'he_uniform')
    m2.add(Dense(4, input_shape = (3, 4)))
    m2.add(layer)
    x = np.random.RandomState(2).randn(2, 3, 4)
    assert m1.forward(x).shape == (2, 3, 4)


def test_unspecified_arguments_observed():
    out = {}
    for name, f in (('units=4.0', lambda: Attention(units = 4.0)),
                    ('np.int64 units', lambda: Attention(units = np.int64(4))),
                    ('heads=True', lambda: MultiHeadAttention(True)),
                    ('heads=2.0', lambda: MultiHeadAttention(2.0))):
        try:
            f(); out[name] = 'accepted'
        except ValueError:
            out[name] = 'ValueError'
        except Exception as e:  # noqa
            out[name] = type(e).__name__
    print(out)
    assert out['heads=True'] == 'ValueError'


def test_build_errors_name_argument():
    with pytest.raises(ValueError, match = 'num_heads'):
        MultiHeadAttention(3).build((6, 8))
    with pytest.raises(ValueError, match = 'input_shape'):
        Attention().build((8,))
    with pytest.raises(ValueError, match = 'input_shape'):
        MultiHeadAttention(2).build((2, 6, 8))
    with pytest.raises(ValueError, match = 'units'):
        Attention(units = 0)
    with pytest.raises(ValueError, match = 'causal'):
        Attention(causal = 1)


import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'acceptance', 'FEAT-005'))


@pytest.mark.parametrize('backend_name', ['numpy', 'torch'])
@pytest.mark.parametrize('kind,causal', [('attn', True), ('attn', False), ('mha', True), ('mha', False)])
@pytest.mark.parametrize('scale', [1.0, 300.0, 3000.0])
def test_auto_equals_manual_extreme_scores(backend_name, kind, causal, scale):
    import f5common as F
    F.need(backend_name)
    F.setup(backend_name, 'manual', 'float64')
    layer = F.make_layer(kind, d_model = 4, built_len = 6, heads = 2, causal = causal)
    x = F.gaussian((2, 5, 4), seed = 3, scale = scale)
    r = F.gaussian((2, 5, 4), seed = 4)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        om, dxm, gm = F.manual_pass(layer, x, r)
        F.B_set_auto = F.setup(backend_name, 'auto', 'float64') if False else None
        from ztlearn import backend as BB
        BB.set_differentiation('auto')
        oa, dxa, ga = F.auto_pass(layer, x, r, backend_name)
    assert np.isfinite(dxm).all() and np.isfinite(dxa).all()
    assert np.abs(dxm - dxa).max() <= 1e-8 * max(1.0, np.abs(dxm).max())
    for k in gm:
        assert np.abs(gm[k] - ga[k]).max() <= 1e-8 * max(1.0, np.abs(gm[k]).max()), k
    F.setup('numpy', 'manual', 'float64')
