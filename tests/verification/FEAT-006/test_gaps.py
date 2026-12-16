"""Verifier gap tests for FEAT-006."""
import math
import os
import tempfile
import warnings

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.dl.layers import (FeedForward, TransformerBlock, PositionalEmbedding, PositionalEncoding,
                               Stack, Residual, Dense, Activation, Dropout)
from ztlearn.dl.models import Sequential


@pytest.fixture(autouse = True)
def state():
    b, m, f = B.get_backend(), B.get_differentiation(), B.floatx()
    B.set_backend('numpy'); B.set_differentiation('manual'); B.set_floatx('float64')
    yield
    for n in ('torch', 'numpy'):
        try:
            B.set_backend(n)
        except ImportError:
            continue
        B.set_floatx('float64')
    B.set_backend(b); B.set_differentiation(m); B.set_floatx(f)


def built(layer, shape, name = 'l'):
    layer.name = name
    layer.build(shape)
    return layer


def val(x):
    return np.asarray(B.to_numpy(x))


def rnd(layer, seed = 0):
    rng = np.random.RandomState(seed)
    for p in layer.parameters():
        p.value = B.asarray(rng.uniform(-1, 1, tuple(B.shape(p.value))), B.dtype(p.value))


def fd(layer, x, eps = 1e-6):
    r = np.random.RandomState(1).randn(*val(layer.forward(B.asarray(x))).shape)
    layer.forward(B.asarray(x))
    gx = val(layer.backward(B.asarray(r)))
    num = np.zeros_like(x)
    for i in np.ndindex(*x.shape):
        xp = x.copy(); xp[i] += eps
        xm = x.copy(); xm[i] -= eps
        num[i] = ((val(layer.forward(B.asarray(xp))) * r).sum() - (val(layer.forward(B.asarray(xm))) * r).sum()) / (2 * eps)
    return np.abs(gx - num).max()


# ---- FeedForward with non-elementwise activation
def test_feedforward_softmax_gradient():
    ff = built(FeedForward(5, 'softmax'), (3, 4)); rnd(ff)
    x = np.random.RandomState(2).randn(2, 3, 4)
    err = fd(ff, x)
    assert err < 1e-6, err


@pytest.mark.parametrize('act', ['gelu', 'relu', 'silu', 'tanh', 'sigmoid', 'leaky_relu', 'elu'])
def test_feedforward_activations_grad(act):
    ff = built(FeedForward(5, act), (3, 4)); rnd(ff)
    x = np.random.RandomState(2).randn(2, 3, 4) + 0.05
    assert fd(ff, x) < 1e-5


# ---- PositionalEmbedding gradient ownership / stale state
def test_posemb_grad_ownership_and_second_pass():
    pe = built(PositionalEmbedding(8), (6, 4)); rnd(pe)
    x = np.random.RandomState(0).randn(2, 6, 4)
    pe.forward(B.asarray(x))
    g = np.ones((2, 6, 4))
    gr = B.asarray(g)
    out = pe.backward(gr)
    w_before = val(pe.weights.value).copy()
    grad1 = val(pe.weights.grad).copy()
    assert grad1.shape == (8, 4)
    assert np.all(grad1[6:] == 0) and np.allclose(grad1[:6], 2.0)
    # mutate weights.grad: must not alter anything else
    pe.weights.grad = B.zeros((8, 4))
    assert np.allclose(g, 1.0)
    # second pass of another length
    x2 = np.random.RandomState(0).randn(3, 2, 4)
    y2 = val(pe.forward(B.asarray(x2)))
    assert np.allclose(y2, x2 + w_before[:2])
    pe.backward(B.asarray(np.ones((3, 2, 4))))
    g2 = val(pe.weights.grad)
    assert np.allclose(g2[:2], 3.0) and np.all(g2[2:] == 0)
    # first-pass copy is untouched
    assert np.allclose(grad1[:6], 2.0)
    with pytest.raises(ValueError):
        pe.forward(B.asarray(np.zeros((1, 9, 4))))
    # forward after error: still usable
    pe.forward(B.asarray(np.zeros((1, 8, 4))))


def test_posemb_returned_gradient_aliasing():
    pe = built(PositionalEmbedding(), (3, 4)); rnd(pe)
    pe.forward(B.asarray(np.zeros((2, 3, 4))))
    g = np.ones((2, 3, 4))
    out = val(pe.backward(B.asarray(g)))
    assert np.array_equal(out, g)


# ---- PositionalEncoding
def test_posenc_long_and_float32():
    pe = built(PositionalEncoding(), (4, 7))
    L, D = 4096, 7
    x = np.zeros((1, L, D))
    y = val(pe.forward(B.asarray(x)))[0]
    for t in (0, 1, 1000, 4095):
        for c in range(D):
            a = t / 10000.0 ** ((c - c % 2) / D)
            ref = math.sin(a) if c % 2 == 0 else math.cos(a)
            assert abs(y[t, c] - ref) < 1e-10
    B.set_floatx('float32')
    pe2 = built(PositionalEncoding(), (4, 7))
    y32 = pe2.forward(B.asarray(np.zeros((1, L, D)), dtype = 'float32'))
    assert val(y32).dtype == np.float32
    assert np.abs(val(y32)[0] - y).max() < 1e-4


@pytest.mark.parametrize('D', [1, 2, 5, 8])
def test_posenc_D(D):
    pe = built(PositionalEncoding(), (3, D))
    y = val(pe.forward(B.asarray(np.zeros((2, 3, D)))))
    assert np.all(np.abs(y) <= 1)
    assert np.array_equal(y[0], y[1])


def test_posenc_torch_no_grad_through_table():
    torch = pytest.importorskip('torch')
    B.set_backend('torch'); B.set_floatx('float64'); B.set_differentiation('auto')
    pe = built(PositionalEncoding(), (4, 6))
    x = torch.zeros(2, 4, 6, dtype = torch.float64, requires_grad = True)
    y = pe.forward(x)
    assert y.requires_grad
    (y * 1.0).sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))
    t = pe.table(4, 6, 'float64')
    assert not t.requires_grad


# ---- TransformerBlock
def block_pair(**kw):
    a = built(TransformerBlock(2, **kw), (5, 4), 'b'); rnd(a, 3)
    return a


def test_block_frozen_with_dropout():
    blk = block_pair(dropout = 0.3)
    blk.trainable = False
    x = np.random.RandomState(4).randn(2, 5, 4)
    B.seed(1)
    blk.forward(B.asarray(x), True)
    g = blk.backward(B.asarray(np.ones((2, 5, 4))))
    assert val(g).shape == (2, 5, 4)
    assert all(p.grad is None or float(np.abs(val(p.grad)).sum()) == 0.0 for p in blk.parameters())


def test_block_rebuild_other_D_and_independent_blocks():
    blk = TransformerBlock(2); blk.name = 'b'
    blk.build((3, 4))
    n1 = [p.name for p in blk.parameters()]
    blk.build((3, 8))
    ps = {p.name: tuple(B.shape(p.value)) for p in blk.parameters()}
    assert len(ps) == 16 and ps['b/feed_forward/hidden/weights'] == (8, 32)
    a = built(TransformerBlock(2), (3, 4), 'a'); b = built(TransformerBlock(2), (3, 4), 'b')
    assert not {id(p) for p in a.parameters()} & {id(p) for p in b.parameters()}
    assert not {p.name for p in a.parameters()} & {p.name for p in b.parameters()}


def test_block_rebuild_drops_dropout():
    blk = TransformerBlock(2, dropout = 0.2); blk.name = 'b'
    blk.build((3, 4))
    assert len(blk.parameters()) == 16


def test_block_attention_weights_aliasing():
    blk = block_pair()
    assert blk.attention_weights is None
    blk.forward(B.asarray(np.random.randn(2, 5, 4)))
    w = blk.attention_weights
    assert w.shape == (2, 2, 5, 5)
    with pytest.raises(AttributeError):
        blk.attention_weights = 1
    w0 = val(w).copy()
    blk.forward(B.asarray(np.random.randn(2, 5, 4)))
    assert np.array_equal(val(w), w0)  # earlier array not mutated in place


def test_block_long_sequence_and_variable_length():
    blk = block_pair(causal = True)
    x = np.random.RandomState(0).randn(1, 300, 4)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        y = val(blk.forward(B.asarray(x)))
        g = val(blk.backward(B.asarray(np.ones_like(x))))
    assert np.isfinite(y).all() and np.isfinite(g).all()


def test_block_scaled_1000_and_T1():
    for T in (1, 5):
        blk = built(TransformerBlock(2, normalization = 'rms'), (T, 4), 'b'); rnd(blk)
        x = 1000 * np.random.RandomState(0).randn(2, T, 4)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            y = val(blk.forward(B.asarray(x)))
            g = val(blk.backward(B.asarray(np.ones_like(x))))
        assert np.isfinite(y).all() and np.isfinite(g).all()
        assert all(np.isfinite(val(p.grad)).all() for p in blk.parameters())


def test_block_in_stack_and_residual():
    s = built(Stack(TransformerBlock(2), PositionalEncoding()) if False else Stack(PositionalEncoding(), TransformerBlock(2, causal = True)), (5, 4), 's')
    rnd(s)
    x = np.random.RandomState(0).randn(2, 5, 4)
    assert fd(s, x) < 1e-5
    r = built(Residual(FeedForward(), PositionalEmbedding()), (5, 4), 'r'); rnd(r)
    assert fd(r, x) < 1e-5


def test_arg_gaps():
    for bad in (np.int64(2),):
        TransformerBlock(bad)  # numpy ints accepted?
    for kw in ({'dropout': 0}, {'dropout': np.float64(0.1)}):
        TransformerBlock(2, **kw)
    with pytest.raises(ValueError):
        TransformerBlock(2, activation = 3)
    with pytest.raises(ValueError):
        FeedForward(activation = None)
    with pytest.raises(ValueError):
        FeedForward(units = 0)
    with pytest.raises(ValueError):
        FeedForward(units = 2.0)
    with pytest.raises(ValueError):
        PositionalEmbedding(0)
    for cls in (TransformerBlock, PositionalEmbedding, PositionalEncoding):
        l = cls(2) if cls is TransformerBlock else cls()
        with pytest.raises(ValueError):
            l.name = 'x'; l.build((3, 4, 4))
        with pytest.raises(ValueError):
            l = cls(2) if cls is TransformerBlock else cls(); l.name = 'x'; l.build((4,))
    with pytest.raises(ValueError):
        TransformerBlock(3).build((6, 8))
    with pytest.raises(ValueError):
        PositionalEmbedding(max_length = 4).build((6, 8))
    with pytest.raises(TypeError):
        TransformerBlock(2, input_shape = (3, 4))
    with pytest.raises(TypeError):
        FeedForward(input_shape = (3, 4))


def test_save_load_rms_and_large_max_length():
    def make():
        m = Sequential(init_method = 'he_uniform')
        m.add(Dense(8, input_shape = (5, 3)))
        m.add(PositionalEmbedding(12))
        m.add(TransformerBlock(2, normalization = 'rms', dropout = 0.1, causal = True))
        m.add(Dense(4))
        m.compile(loss = 'scce', optimizer = 'adam')
        return m
    m1, m2 = make(), make()
    x = np.random.RandomState(0).randn(3, 5, 3)
    p = os.path.join(tempfile.mkdtemp(), 'w.npz')
    m1.save_weights(p)
    m2.load_weights(p)
    assert np.array_equal(val(m1.predict(x)), val(m2.predict(x)))
    # longer sequence than built (<= max_length) in both models: block handles
    x2 = np.random.RandomState(1).randn(2, 9, 3)
    y1 = val(m1.layers[0].forward(B.asarray(x2)))
    assert y1.shape == (2, 9, 8)


def _grads(be, mode):
    """training=True gradients of a dropout block model with fixed masks, read just before the optimizer step."""
    B.set_backend(be); B.set_floatx('float64'); B.set_differentiation(mode)
    m = Sequential(init_method = 'he_uniform')
    m.add(Dense(4, input_shape = (5, 3)))
    m.add(TransformerBlock(2, dropout = 0.3))
    m.add(Dense(4))
    m.compile(loss = 'scce', optimizer = 'adam')
    rng = np.random.RandomState(3)
    for p in m.parameters():
        p.value = B.asarray(rng.uniform(-1, 1, tuple(B.shape(p.value))), 'float64')
    masks = [(np.random.RandomState(100 + i).rand(2, 5, 4) < 0.7).astype('float64') for i in range(2)]
    blk = m.layers[1]

    def make(i, d):
        def fwd(inputs, training = False):
            if training:
                d.mask = B.asarray(masks[i], 'float64')
                return inputs * d.mask
            d.mask = None
            return inputs
        return fwd
    for i, d in enumerate((blk.dropout_1_layer, blk.dropout_2_layer)):
        d.forward = make(i, d)
    grads = {}

    def spy(parameters, epoch_num):
        for q in parameters:
            if q.grad is not None:
                grads[q.name] = np.array(val(q.grad))
    m.optimizer.step = spy
    x = np.random.RandomState(7).randn(2, 5, 3)
    y = np.random.RandomState(8).randint(0, 4, (2, 5))
    m.train_on_batch(x, y)
    return grads


def test_dropout_block_manual_auto_and_torch_agree():
    pytest.importorskip('torch')
    res = {(be, md): _grads(be, md) for be in ('numpy', 'torch') for md in ('manual', 'auto')}
    ref = res[('numpy', 'manual')]
    assert len(ref) > 10
    for k, g in res.items():
        assert set(g) == set(ref), k
        for n in ref:
            assert np.abs(g[n] - ref[n]).max() < 1e-8, (k, n)


