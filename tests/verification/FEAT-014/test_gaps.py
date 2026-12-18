"""Verifier gap tests for FEAT-014 (CrossAttention, DecoderBlock). Written from spec sections 4, 8 and 9 with an independent numpy
formulation; nothing is taken from tests/acceptance/FEAT-014. Sizes and head counts differ from the locked cases on purpose."""
import os
import subprocess
import sys
import tempfile
import zlib

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn import autodiff
from ztlearn.dl.layers import (CrossAttention, DecoderBlock, TransformerBlock, MultiHeadAttention, Layer, Dense)
from ztlearn.dl.models import Sequential

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
PY = os.path.join(ROOT, '.venv', 'bin', 'python')


@pytest.fixture(autouse = True)
def restore():
    yield
    B.set_backend('numpy'); B.set_floatx('float32'); B.set_differentiation('manual')


def use(name = 'numpy', mode = 'manual', floatx = 'float64', seed = 5):
    if name == 'torch':
        pytest.importorskip('torch')
    B.set_backend(name); B.set_floatx(floatx); B.set_differentiation(mode); B.seed(seed)


def val(x):
    return np.array(B.to_numpy(x), copy = True)


def arr(a):
    return B.asarray(np.array(a), dtype = B.floatx())


def seeded(layer, seed = 3, scale = 0.4):
    for p in layer.parameters():
        rng = np.random.RandomState((seed * 7919 + zlib.crc32(p.name.encode())) % (2 ** 32))
        a = rng.uniform(-scale, scale, tuple(p.value.shape))
        if p.name.endswith('gamma'):
            a = a + 1.0
        p.value[...] = arr(a)


def short(layer, p):
    return p.name[len(layer.name) + 1:]


def pd(layer):
    return {short(layer, p): val(p.value).astype('float64') for p in layer.parameters()}


# ------------------------------------------------------------ independent numpy references
def smax(s):
    s = s - s.max(-1, keepdims = True)
    e = np.exp(s)
    return e / e.sum(-1, keepdims = True)


def lin(P, x, n):
    return x @ P[n + '/weights'] + P[n + '/bias']


def heads(a, h):
    N, T, D = a.shape
    return a.reshape(N, T, h, D // h).transpose(0, 2, 1, 3)


def cross_np(x, c, P, h, pre = ''):
    Q, K, V = heads(lin(P, x, pre + 'query'), h), heads(lin(P, c, pre + 'key'), h), heads(lin(P, c, pre + 'value'), h)
    A = smax(np.einsum('nhtd,nhsd->nhts', Q, K) / np.sqrt(Q.shape[-1]))
    O = np.einsum('nhts,nhsd->nhtd', A, V)
    N, _, T, d = O.shape
    return lin(P, O.transpose(0, 2, 1, 3).reshape(N, T, -1), pre + 'output'), A


def self_np(x, P, h, causal, pre):
    Q, K, V = (heads(lin(P, x, pre + n), h) for n in ('query', 'key', 'value'))
    s = np.einsum('nhtd,nhsd->nhts', Q, K) / np.sqrt(Q.shape[-1])
    if causal:
        T = x.shape[1]
        s = np.where(np.tril(np.ones((T, T), bool)), s, -1e30)
    A = smax(s)
    O = np.einsum('nhts,nhsd->nhtd', A, V)
    N, _, T, d = O.shape
    return lin(P, O.transpose(0, 2, 1, 3).reshape(N, T, -1), pre + 'output')


def norm_np(x, P, n, kind):
    if kind == 'layer':
        m = x.mean(-1, keepdims = True)
        v = x.var(-1, keepdims = True)
        return (x - m) / np.sqrt(v + 1e-5) * P[n + '/gamma'] + P[n + '/beta']
    return x / np.sqrt((x ** 2).mean(-1, keepdims = True) + 1e-6) * P[n + '/gamma']


def gelu(x):
    from math import erf
    return 0.5 * x * (1 + np.vectorize(erf)(x / np.sqrt(2)))


def block_np(x, c, P, h, causal, kind):
    a = x + self_np(norm_np(x, P, 'norm_1', kind), P, h, causal, 'attention/')
    b = a + cross_np(norm_np(a, P, 'norm_2', kind), c, P, h, 'cross_attention/')[0]
    f = norm_np(b, P, 'norm_3', kind)
    f = lin(P, f, 'feed_forward/hidden')
    f = lin(P, gelu(f), 'feed_forward/output')
    return b + f


def rnd(*shape, seed = 0):
    return np.random.RandomState(seed).randn(*shape)


def fd(f, a, h = 1e-6):
    g = np.zeros_like(a)
    it = np.nditer(a, flags = ['multi_index'])
    for _ in it:
        i = it.multi_index
        o = a[i]
        a[i] = o + h; p = f(a)
        a[i] = o - h; m = f(a)
        a[i] = o
        g[i] = (p - m) / (2 * h)
    return g


def rel(got, ref, tol = 1e-6):
    assert np.max(np.abs(got - ref)) <= tol * max(1, np.max(np.abs(ref))), np.max(np.abs(got - ref))


CROSS = [  # N, T, D, S, C, heads
    (1, 1, 6, 1, 3, 3), (2, 3, 12, 9, 5, 4), (3, 7, 4, 2, 4, 1), (2, 5, 6, 5, 11, 2), (1, 13, 8, 17, 8, 8)]


@pytest.mark.parametrize('backend', ['numpy', 'torch'])
@pytest.mark.parametrize('case', CROSS)
def test_cross_forward_vs_independent_numpy(backend, case):
    N, T, D, S, C, h = case
    use(backend)
    L = CrossAttention(h); L.name = 'cx'; L.build([(T, D), (S, C)]); seeded(L)
    # pass with other lengths than at build
    for t, s in [(T, S), (T + 2, 1), (1, S + 3)]:
        x, c = rnd(N, t, D, seed = 1), rnd(N, s, C, seed = 2)
        y = val(L.forward([arr(x), arr(c)], False))
        ref, A = cross_np(x, c, {k[0:]: v for k, v in pd(L).items()}, h)
        rel(y, ref, 1e-10)
        rel(val(L.attention_weights), A, 1e-10)
        assert y.shape == (N, t, D)
        assert np.allclose(val(L.attention_weights).sum(-1), 1)


@pytest.mark.parametrize('backend', ['numpy', 'torch'])
@pytest.mark.parametrize('case', CROSS)
def test_cross_gradients_fd_and_modes(backend, case):
    N, T, D, S, C, h = case
    use(backend)
    L = CrossAttention(h); L.name = 'cx'; L.build([(T, D), (S, C)]); seeded(L)
    x, c, r = rnd(N, T, D, seed = 1), rnd(N, S, C, seed = 2), rnd(N, T, D, seed = 3)

    def f(xv, cv):
        return float(np.sum(val(L.forward([arr(xv), arr(cv)], False)) * r))

    L.forward([arr(x), arr(c)], True)
    gx, gc = L.backward(arr(r))
    pg = {short(L, p): val(p.grad) for p in L.parameters()}
    rel(val(gx), fd(lambda v: f(v, c), x.copy()))
    rel(val(gc), fd(lambda v: f(x, v), c.copy()))
    for p in L.parameters():
        orig = val(p.value)

        def probe(v, p = p):
            p.value[...] = arr(v)
            return f(x, c)
        num = fd(probe, orig.copy())
        p.value[...] = arr(orig)
        rel(pg[short(L, p)], num)
    assert len(pg) == 8


@pytest.mark.parametrize('case', CROSS[:4])
def test_cross_auto_and_torch_equal_numpy_manual(case):
    pytest.importorskip('torch')
    N, T, D, S, C, h = case
    x, c, r = rnd(N, T, D, seed = 1), rnd(N, S, C, seed = 2), rnd(N, T, D, seed = 3)
    use('numpy', 'manual')
    L = CrossAttention(h); L.name = 'cx'; L.build([(T, D), (S, C)]); seeded(L)
    W = {p.name: val(p.value) for p in L.parameters()}
    y0 = val(L.forward([arr(x), arr(c)], True)); gx0, gc0 = (val(g) for g in L.backward(arr(r)))
    g0 = {p.name: val(p.grad) for p in L.parameters()}
    # numpy tape
    B.set_differentiation('auto')
    for p in L.parameters():
        p.grad = None
    params = L.parameters()
    xv, cv = autodiff.Variable(x.copy()), autodiff.Variable(c.copy())
    with autodiff.record(params):
        out = L.forward([xv, cv], True)
        s = B.sum(out * r)
    autodiff.backward(s, list(params) + [xv, cv])
    assert np.max(np.abs(val(xv.grad) - gx0)) < 1e-9 and np.max(np.abs(val(cv.grad) - gc0)) < 1e-9
    for p in params:
        assert np.max(np.abs(val(p.grad) - g0[p.name])) < 1e-9, p.name
    # torch
    import torch
    use('torch', 'manual')
    T2 = CrossAttention(h); T2.name = 'cx'; T2.build([(T, D), (S, C)])
    for p in T2.parameters():
        p.value[...] = arr(W[p.name])
    y1 = val(T2.forward([arr(x), arr(c)], True)); gx1, gc1 = (val(g) for g in T2.backward(arr(r)))
    assert np.max(np.abs(y1 - y0)) < 1e-9 and np.max(np.abs(gx1 - gx0)) < 1e-9 and np.max(np.abs(gc1 - gc0)) < 1e-9
    for p in T2.parameters():
        assert np.max(np.abs(val(p.grad) - g0[p.name])) < 1e-9
    # torch autograd
    params = T2.parameters()
    originals = [p.value for p in params]
    for p in params:
        p.value = p.value.detach().clone().requires_grad_(True)
    xt = torch.tensor(x, requires_grad = True); ct = torch.tensor(c, requires_grad = True)
    out = T2.forward([xt, ct], True)
    grads = torch.autograd.grad((out * torch.tensor(r)).sum(), [xt, ct] + [p.value for p in params])
    assert np.max(np.abs(val(grads[0]) - gx0)) < 1e-9 and np.max(np.abs(val(grads[1]) - gc0)) < 1e-9
    for p, g in zip(params, grads[2:]):
        assert np.max(np.abs(val(g) - g0[p.name])) < 1e-9


BLOCK = [  # N, T, D, S, C, heads, causal, norm, units
    (1, 1, 6, 1, 3, 3, True, 'layer', None), (2, 4, 6, 7, 5, 3, True, 'rms', 10), (2, 5, 4, 3, 4, 1, False, 'layer', 7),
    (1, 6, 8, 4, 9, 4, True, 'layer', None)]


def make_block(case, dropout = 0.0):
    N, T, D, S, C, h, causal, norm, units = case
    L = DecoderBlock(h, units = units, dropout = dropout, causal = causal, normalization = norm)
    L.name = 'db'; L.build([(T, D), (S, C)]); seeded(L)
    return L


@pytest.mark.parametrize('backend', ['numpy', 'torch'])
@pytest.mark.parametrize('case', BLOCK)
def test_block_forward_vs_independent_formula(backend, case):
    N, T, D, S, C, h, causal, norm, units = case
    use(backend)
    L = make_block(case)
    x, c = rnd(N, T, D, seed = 1), rnd(N, S, C, seed = 2)
    y = val(L.forward([arr(x), arr(c)], False))
    rel(y, block_np(x, c, pd(L), h, causal, norm), 1e-10)
    # shorter / longer than build
    x2, c2 = rnd(N, T + 3, D, seed = 4), rnd(N, 1, C, seed = 5)
    rel(val(L.forward([arr(x2), arr(c2)], False)), block_np(x2, c2, pd(L), h, causal, norm), 1e-10)
    assert val(L.cross_attention_weights).shape == (N, h, T + 3, 1)
    assert val(L.attention_weights).shape == (N, h, T + 3, T + 3)


@pytest.mark.parametrize('case', BLOCK)
def test_block_gradients_fd_both_backends_and_auto(case):
    N, T, D, S, C, h, causal, norm, units = case
    x, c, r = rnd(N, T, D, seed = 1), rnd(N, S, C, seed = 2), rnd(N, T, D, seed = 3)
    results = {}
    for backend in ('numpy', 'torch'):
        use(backend)
        L = make_block(case)
        W = {p.name: val(p.value) for p in L.parameters()}
        L.forward([arr(x), arr(c)], True)
        gx, gc = L.backward(arr(r))
        results[backend] = (val(gx), val(gc), {p.name: val(p.grad) for p in L.parameters()})
        if backend == 'numpy':
            def f(xv, cv):
                return float(np.sum(val(L.forward([arr(xv), arr(cv)], False)) * r))
            rel(results['numpy'][0], fd(lambda v: f(v, c), x.copy()))
            rel(results['numpy'][1], fd(lambda v: f(x, v), c.copy()))
            for p in L.parameters():
                orig = val(p.value)

                def probe(v, p = p):
                    p.value[...] = arr(v)
                    return f(x, c)
                num = fd(probe, orig.copy())
                p.value[...] = arr(orig)
                rel(results['numpy'][2][p.name], num)
            # auto on the tape
            B.set_differentiation('auto')
            for p in L.parameters():
                p.grad = None
            params = L.parameters()
            xv, cv = autodiff.Variable(x.copy()), autodiff.Variable(c.copy())
            with autodiff.record(params):
                out = L.forward([xv, cv], True)
                s = B.sum(out * r)
            autodiff.backward(s, list(params) + [xv, cv])
            assert np.max(np.abs(val(xv.grad) - results['numpy'][0])) < 1e-9
            assert np.max(np.abs(val(cv.grad) - results['numpy'][1])) < 1e-9
            for p in params:
                assert np.max(np.abs(val(p.grad) - results['numpy'][2][p.name])) < 1e-9
        else:
            pass
    # torch from the numpy weights is not guaranteed equal here (seeded by name, so it is): compare
    a, b = results['numpy'], results['torch']
    assert np.max(np.abs(a[0] - b[0])) < 1e-9 and np.max(np.abs(a[1] - b[1])) < 1e-9
    for k in a[2]:
        assert np.max(np.abs(a[2][k] - b[2][k])) < 1e-9, k


def test_block_dropout_training_manual_equals_auto_same_seed_and_inference_exact():
    case = BLOCK[1]
    N, T, D, S, C, h, causal, norm, units = case
    x, c, r = rnd(N, T, D, seed = 1), rnd(N, S, C, seed = 2), rnd(N, T, D, seed = 3)
    use('numpy')
    L = make_block(case, dropout = 0.3)
    assert [l.name.split('/')[-1] for l in L.sublayers()][-3:] == ['dropout_1', 'dropout_2', 'dropout_3']
    rel(val(L.forward([arr(x), arr(c)], False)), block_np(x, c, pd(L), h, causal, norm), 1e-10)
    B.seed(9); y0 = val(L.forward([arr(x), arr(c)], True)); gx0, gc0 = (val(g) for g in L.backward(arr(r)))
    assert np.abs(y0 - block_np(x, c, pd(L), h, causal, norm)).max() > 1e-6   # dropout did something
    g0 = {p.name: val(p.grad) for p in L.parameters()}
    B.set_differentiation('auto')
    for p in L.parameters():
        p.grad = None
    params = L.parameters()
    xv, cv = autodiff.Variable(x.copy()), autodiff.Variable(c.copy())
    B.seed(9)
    with autodiff.record(params):
        out = L.forward([xv, cv], True)
        s = B.sum(out * r)
    autodiff.backward(s, list(params) + [xv, cv])
    assert np.max(np.abs(val(out.value) - y0)) < 1e-9
    assert np.max(np.abs(val(xv.grad) - gx0)) < 1e-9 and np.max(np.abs(val(cv.grad) - gc0)) < 1e-9
    for p in params:
        assert np.max(np.abs(val(p.grad) - g0[p.name])) < 1e-9


def test_block_causality_and_context_dependence():
    use('numpy')
    N, T, D, S, C = 2, 6, 8, 5, 3
    L = make_block((N, T, D, S, C, 2, True, 'layer', None))
    x, c = rnd(N, T, D, seed = 1), rnd(N, S, C, seed = 2)
    y = val(L.forward([arr(x), arr(c)], False))
    x2 = x.copy(); x2[:, 3:] += 1.0
    y2 = val(L.forward([arr(x2), arr(c)], False))
    assert np.allclose(y[:, :3], y2[:, :3], atol = 1e-12) and not np.allclose(y[:, 3:], y2[:, 3:])
    for s in range(S):
        c2 = c.copy(); c2[:, s] += 0.5
        y3 = val(L.forward([arr(x), arr(c2)], False))
        assert all(np.abs(y3[:, t] - y[:, t]).max() > 1e-8 for t in range(T)), s


def test_same_context_two_blocks_sum_of_gradients_is_fd():
    use('numpy')
    N, T, D, S, C = 2, 3, 6, 4, 5
    A = make_block((N, T, D, S, C, 2, True, 'layer', None)); A.name = 'a'
    A2 = DecoderBlock(3); A2.name = 'b'; A2.build([(T, D), (S, C)]); seeded(A2, 11)
    x, c, r = rnd(N, T, D, seed = 1), rnd(N, S, C, seed = 2), rnd(N, T, D, seed = 3)

    def run(cv):
        return A2.forward([A.forward([arr(x), arr(cv)], False), arr(cv)], False)
    out = A2.forward([A.forward([arr(x), arr(c)], True), arr(c)], True)
    g2x, g2c = A2.backward(arr(r))
    g1x, g1c = A.backward(g2x)
    total = val(g1c) + val(g2c)
    rel(total, fd(lambda v: float(np.sum(val(run(v)) * r)), c.copy()))


def test_float32_dtype_and_tolerance():
    use('numpy', floatx = 'float32')
    L = CrossAttention(2); L.build([(3, 8), (5, 6)]); seeded(L)
    x, c = rnd(2, 3, 8).astype('float32'), rnd(2, 5, 6).astype('float32')
    y = L.forward([arr(x), arr(c)], False)
    assert val(y).dtype == np.float32 and val(L.attention_weights).dtype == np.float32
    D = DecoderBlock(2); D.build([(3, 8), (5, 6)])
    assert val(D.forward([arr(x), arr(c)], False)).dtype == np.float32
    gx, gc = D.backward(arr(rnd(2, 3, 8)))
    assert val(gx).dtype == np.float32 and val(gc).dtype == np.float32


def test_frozen_and_rebuild_and_tuple_input():
    use('numpy')
    L = make_block(BLOCK[0]); L.forward((arr(rnd(1, 1, 6)), arr(rnd(1, 1, 3))), True)
    for p in L.parameters():
        p.grad = None
    L.trainable = False
    res = L.backward(arr(rnd(1, 1, 6)))
    assert len(res) == 2 and all(p.grad is None for p in L.parameters())
    assert res[1].shape == (1, 1, 3)
    L.trainable = True
    old = {p.name: id(p) for p in L.parameters()}
    L.build([(2, 6), (3, 3)])
    assert L.attention_weights is None and L.cross_attention_weights is None
    assert len(L.parameters()) == len(old)
    names = [p.name for p in L.parameters()]
    assert len(set(names)) == len(names)
    assert not any(id(p) == old[p.name] for p in L.parameters())


def test_errors_and_state_after_error():
    use('numpy')
    for bad in (0, -1, 1.5, True, '2', None):
        with pytest.raises(ValueError):
            CrossAttention(bad)
        with pytest.raises(ValueError):
            DecoderBlock(bad)
    for kw in (dict(dropout = 1.0), dict(dropout = -0.1), dict(dropout = True), dict(causal = 1), dict(normalization = 'batch'),
               dict(units = 0), dict(activation = 'nope')):
        with pytest.raises(ValueError):
            DecoderBlock(2, **kw)
    for shape in ((5, 8), [(5, 8)], [(5, 8), (7, 6), (1, 1)], [(5, 8), (7,)], [(5, 8, 2), (7, 6)], [(5, 8), 7], [(5.0, 8), (7, 6)], [(True, 8), (7, 6)]):
        for cls in (CrossAttention, DecoderBlock):
            L = cls(2)
            with pytest.raises(ValueError) as e:
                L.build(shape)
            assert '(T, D)' in str(e.value) and '(S, C)' in str(e.value)
            assert L.parameters() == []
    for cls in (CrossAttention, DecoderBlock):
        L = cls(3)
        with pytest.raises(ValueError) as e:
            L.build([(5, 8), (7, 6)])
        assert '3' in str(e.value) and '8' in str(e.value)
        assert L.parameters() == []
    # Sequential refuses
    for cls in (CrossAttention, DecoderBlock):
        m = Sequential(); m.add(Dense(8, input_shape = (5, 8)))
        with pytest.raises(ValueError):
            m.add(cls(2))
    # forward errors
    L = CrossAttention(2); L.build([(5, 8), (7, 6)]); seeded(L)
    x, c = arr(rnd(3, 5, 8)), arr(rnd(3, 7, 6))
    for bad in (x, [x], [x, c, c], (x,), 'xy', None, [x, 3], [x, arr(rnd(3, 6))], {'a': x}):
        with pytest.raises(ValueError) as e:
            L.forward(bad)
        assert '[x, context]' in str(e.value)
    with pytest.raises(ValueError) as e:
        L.forward([x, arr(rnd(4, 7, 6))])
    assert '3' in str(e.value) and '4' in str(e.value)
    # usable after error
    assert val(L.forward([x, c])).shape == (3, 5, 8)
    # decoder batch mismatch
    D = DecoderBlock(2); D.build([(5, 8), (7, 6)])
    with pytest.raises(ValueError):
        D.forward([x, arr(rnd(2, 7, 6))])
    assert val(D.forward([x, c])).shape == (3, 5, 8)


def test_no_own_parameters_names_and_order():
    use('numpy')
    D = DecoderBlock(2, dropout = 0.1); D.name = 'z'; D.build([(5, 8), (7, 6)])
    assert [s.name for s in D.sublayers()] == ['z/' + n for n in ('norm_1', 'attention', 'norm_2', 'cross_attention', 'norm_3', 'feed_forward', 'dropout_1', 'dropout_2', 'dropout_3')]
    assert D._parameters == [] if hasattr(D, '_parameters') else True
    names = [p.name for p in D.parameters()]
    assert len(names) == len(set(names))
    assert all(n.startswith('z/') for n in names)
    assert 'z/cross_attention/key/weights' in names and 'z/cross_attention/key/bias' in names
    kw = [p for p in D.parameters() if p.name == 'z/cross_attention/key/weights'][0]
    assert tuple(kw.value.shape) == (6, 8)
    assert D.input_shape == ((5, 8), (7, 6)) and D.output_shape == (5, 8)


# ------------------------------------------------------------ a composite trained with fit, both modes, both backends
class EncDec(Layer):
    def __init__(self, heads, input_shape = None):
        self.heads = heads
        self.input_shape = input_shape

    def create_parameters(self):
        shape = tuple(self.input_shape)
        self.enc = self.build_sublayer('encoder', TransformerBlock(self.heads), shape)
        self.dec = self.build_sublayer('decoder', DecoderBlock(self.heads, dropout = 0.1), [shape, tuple(self.enc.output_shape)])

    def forward(self, inputs, training = False):
        m = self.enc.forward(inputs, training)
        return self.dec.forward([inputs, m], training)

    def backward(self, grad):
        gx, gm = self.dec.backward(grad)
        return gx + self.enc.backward(gm)


def traced(model):
    bad = []

    def walk(v, w):
        if isinstance(v, autodiff.Variable):
            bad.append(w)
        elif hasattr(v, 'requires_grad') and hasattr(v, 'grad_fn') and (v.requires_grad or v.grad_fn is not None):
            bad.append(w)
        elif isinstance(v, (list, tuple)):
            [walk(i, w) for i in v]
        elif isinstance(v, dict):
            [walk(i, w) for i in v.values()]
    for l in model.all_layers():
        for k, v in vars(l).items():
            walk(v, l.name + '.' + k)
    for p in model.parameters():
        walk(p.value, p.name); walk(p.grad, p.name + '.grad')
    return bad


def build_model():
    m = Sequential(init_method = 'glorot_uniform')
    m.add(Dense(8, input_shape = (4, 5)))
    m.add(EncDec(2))
    m.add(Dense(3))
    m.compile(loss = 'mean_squared_error', optimizer = 'adam')
    return m


@pytest.mark.parametrize('backend,mode', [('numpy', 'manual'), ('numpy', 'auto'), ('torch', 'manual'), ('torch', 'auto')])
def test_composite_trains_saves_loads_no_traced(backend, mode, tmp_path):
    use(backend, mode, 'float32', seed = 21)
    rng = np.random.RandomState(1)
    X = rng.randn(16, 4, 5).astype('float32'); Y = (rng.randn(16, 4, 3) * 0.5).astype('float32')
    m = build_model()
    def score(r):
        return float(np.mean(r['valid_loss'])) if isinstance(r, dict) else float(r[0])
    before = score(m.evaluate(X, Y))
    m.fit(X, Y, batch_size = 8, epochs = 25, verbose = False)
    a = score(m.evaluate(X, Y))
    assert a < before, (before, a)
    assert traced(m) == []
    for l in m.all_layers():
        assert not any(isinstance(v, (list, tuple)) and len(v) == 2 and all(hasattr(i, 'shape') for i in v) for v in vars(l).values()), l.name
    path = str(tmp_path / 'w')
    m.save_weights(path)
    m2 = build_model()
    m2.load_weights(path if os.path.exists(path) else path + '.npz')
    p1 = val(m.predict(X)); p2 = val(m2.predict(X))
    assert np.max(np.abs(p1 - p2)) < 1e-6


@pytest.mark.parametrize('backend', ['numpy', 'torch'])
def test_first_step_gradients_manual_equal_auto(backend):
    X = np.random.RandomState(1).randn(8, 4, 5); Y = np.random.RandomState(2).randn(8, 4, 3)
    grads = {}
    from ztlearn.differentiation import get_engine
    for mode in ('manual', 'auto'):
        use(backend, mode, 'float64', seed = 4)
        m = build_model()
        for p in m.parameters():
            rng = np.random.RandomState(zlib.crc32(p.name.encode()) % 2 ** 32)
            p.value[...] = arr(rng.uniform(-0.3, 0.3, tuple(p.value.shape)) + (1 if p.name.endswith('gamma') else 0))
        eng = get_engine()
        B.seed(77)
        eng.gradients(m, m.objective, arr(X), arr(Y))
        grads[mode] = {p.name: val(p.grad) for p in m.parameters()}
        assert any(np.abs(g).max() > 0 for g in grads[mode].values())
        eng.release(m)
        assert traced(m) == []
    assert sorted(grads['manual']) == sorted(grads['auto'])
    for k in grads['manual']:
        assert np.max(np.abs(grads['manual'][k] - grads['auto'][k])) < 1e-9, k


# ------------------------------------------------------------ existing layers unchanged against the old tree
def test_existing_layers_bit_identical_to_6b848b0():
    with tempfile.TemporaryDirectory(prefix = 'f14old') as d:
        r = subprocess.run('git -C {} archive 6b848b0 ztlearn | tar -x -C {}'.format(ROOT, d), shell = True, capture_output = True, text = True)
        if r.returncode != 0:
            pytest.fail('git archive refused: ' + r.stderr)
        script = '''
import numpy as np, sys
from ztlearn import backend as B
B.set_floatx('float64'); B.seed(3)
from ztlearn.dl.layers import MultiHeadAttention, TransformerBlock
from ztlearn.dl.models import GPT
import zlib
out = []
def fill(l):
    for p in l.parameters():
        rng = np.random.RandomState(zlib.crc32(p.name.encode()) % 2**32)
        p.value[...] = rng.uniform(-.4, .4, p.value.shape) + (1 if p.name.endswith('gamma') else 0)
x = np.random.RandomState(1).randn(2, 5, 8)
for L in (MultiHeadAttention(2, causal = True), TransformerBlock(4, dropout = 0.0)):
    L.name = 'q'; L.build((5, 8)); fill(L)
    y = L.forward(x, True); g = L.backward(np.ones_like(y)); out += [y, g] + [p.grad for p in L.parameters()]
m = GPT(11, 8, 6, 2, 2) if False else None
np.savez(sys.argv[1], *out)
'''
        sc = os.path.join(d, 'run.py')
        open(sc, 'w').write(script)
        res = {}
        for tag, cwd in (('old', d), ('new', ROOT)):
            env = dict(os.environ, PYTHONPATH = cwd)
            env.pop('ZTLEARN_BACKEND', None)
            o = os.path.join(d, tag + '.npz')
            p = subprocess.run([PY, sc, o], cwd = cwd, env = env, capture_output = True, text = True)
            assert p.returncode == 0, p.stderr
            res[tag] = np.load(o)
        assert sorted(res['old'].files) == sorted(res['new'].files) and len(res['old'].files) > 4
        for k in res['old'].files:
            assert np.array_equal(res['old'][k], res['new'][k]), k
