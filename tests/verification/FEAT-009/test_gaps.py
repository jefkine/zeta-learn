"""Verifier gap tests for FEAT-009 (independent numpy reference; both backends)."""
import math
import os
import tempfile

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.dl.layers import (MixtureOfExperts, TransformerBlock, FeedForward, Dense, Embedding,
                               PositionalEmbedding, Dropout)
from ztlearn.dl.models import Sequential

BACKENDS = ['numpy', 'torch']


def use(name, mode = 'manual', floatx = 'float64'):
    if name == 'torch':
        pytest.importorskip('torch')
    B.set_backend(name)
    B.set_floatx(floatx)
    B.set_differentiation(mode)
    B.seed(5)


@pytest.fixture(autouse = True)
def restore():
    yield
    B.set_backend('numpy'); B.set_floatx('float32'); B.set_differentiation('manual')


def val(x):
    return np.asarray(B.to_numpy(x))


def put(layer, arrays):
    for p in layer.parameters():
        p.value = B.asarray(arrays[p.name], B.floatx())


def rand_params(layer, seed = 1, scale = 0.7):
    rng = np.random.RandomState(seed)
    return {p.name: rng.uniform(-scale, scale, tuple(p.value.shape)) for p in layer.parameters()}


def build(layer, shape, name = 'lyr'):
    layer.name = name
    layer.build(shape)
    return layer


def gelu(x):
    return 0.5 * x * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


ACT = {'gelu': gelu, 'relu': lambda x: np.maximum(x, 0), 'tanh': np.tanh,
       'sigmoid': lambda x: 1 / (1 + np.exp(-x)), 'silu': lambda x: x / (1 + np.exp(-x))}


def ref_weights(scores, k):
    E = scores.shape[-1]
    order = np.argsort(-scores, axis = -1, kind = 'stable')
    kept = np.zeros(scores.shape, bool)
    np.put_along_axis(kept, order[..., :(k or E)], True, axis = -1)
    m = np.where(kept, scores, -np.inf).max(-1, keepdims = True)
    e = np.where(kept, np.exp(scores - m), 0.0)
    return e / e.sum(-1, keepdims = True)


def ref_forward(arrs, name, x, E, k, act = 'gelu'):
    s = x @ arrs[name + '/gate/weights'] + arrs[name + '/gate/bias']
    w = ref_weights(s, k)
    y = 0
    for i in range(E):
        p = name + '/expert_%d/' % i
        h = ACT[act](x @ arrs[p + 'hidden/weights'] + arrs[p + 'hidden/bias'])
        y = y + w[..., i:i + 1] * (h @ arrs[p + 'output/weights'] + arrs[p + 'output/bias'])
    return y, w


# ---------------------------------------------------------------- forward, ranks, many experts, top_k = 1
@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('floatx', ['float64', 'float32'])
@pytest.mark.parametrize('E,k', [(12, 1), (12, 5), (12, None), (2, 1)])
@pytest.mark.parametrize('shape', [(5, 6), (2, 3, 6), (2, 2, 3, 6)])
def test_forward_reference(backend, floatx, E, k, shape):
    use(backend, floatx = floatx)
    layer = build(MixtureOfExperts(E, top_k = k, units = 3), shape[1:])
    arrs = rand_params(layer)
    put(layer, arrs)
    x = np.random.RandomState(2).randn(*shape)
    y = val(layer.forward(B.asarray(x, B.floatx())))
    ry, rw = ref_forward(arrs, 'lyr', x, E, k)
    tol = 1e-10 if floatx == 'float64' else 2e-4
    assert y.shape == shape
    assert np.abs(y - ry).max() < tol
    gw = val(layer.gate_weights)
    assert gw.shape == shape[:-1] + (E,)
    if k:
        assert ((gw != 0).sum(-1) == k).all()
        assert ((gw != 0) == (rw != 0)).all()
    assert np.abs(gw.sum(-1) - 1).max() < 1e-5


# ---------------------------------------------------------------- ties at the k-th place, integer scores (exact in float32)
@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('floatx', ['float64', 'float32'])
def test_ties_many_equal(backend, floatx):
    use(backend, floatx = floatx)
    cases = [([1, 2, 2, 2, 0], 2), ([1, 2, 2, 2, 0], 3), ([1, 2, 2, 2, 0], 1), ([3, 3, 3, 3, 3], 3),
             ([0, 5, 5, 5, 5, 1], 3), ([2, 1, 2, 1, 2], 2), ([2, 1, 2, 1, 2], 4), ([7, 7, 0], 2)]
    for scores, k in cases:
        E = len(scores)
        layer = build(MixtureOfExperts(E, top_k = k, units = 2), (3, 4))
        arrs = rand_params(layer)
        arrs['lyr/gate/weights'] = np.zeros((4, E))
        arrs['lyr/gate/bias'] = np.array(scores, float)
        put(layer, arrs)
        layer.forward(B.asarray(np.random.RandomState(0).randn(2, 3, 4), B.floatx()))
        gw = val(layer.gate_weights)
        want = ref_weights(np.broadcast_to(np.array(scores, float), (2, 3, E)), k)
        assert np.abs(gw - want).max() < 1e-6, (scores, k, gw[0, 0], want[0, 0])
        assert ((gw != 0) == (want != 0)).all()


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('floatx', ['float64', 'float32'])
def test_ties_random_integer_scores(backend, floatx):
    use(backend, floatx = floatx)
    E, k = 7, 3
    layer = build(MixtureOfExperts(E, top_k = k, units = 2), (6, 4))
    arrs = rand_params(layer)
    rng = np.random.RandomState(4)
    arrs['lyr/gate/weights'] = rng.randint(-1, 2, (4, E)).astype(float)
    arrs['lyr/gate/bias'] = rng.randint(-1, 2, (E,)).astype(float)
    put(layer, arrs)
    x = rng.randint(-1, 2, (4, 6, 4)).astype(float)
    layer.forward(B.asarray(x, B.floatx()))
    s = x @ arrs['lyr/gate/weights'] + arrs['lyr/gate/bias']
    want = ref_weights(s, k)
    gw = val(layer.gate_weights)
    assert ((gw != 0) == (want != 0)).all()
    assert np.abs(gw - want).max() < 1e-6


# ---------------------------------------------------------------- finite differences in untested configurations
def run(layers, x, training):
    h = B.asarray(x, B.floatx())
    for l in layers:
        h = l.forward(h, training)
    return h


def chain_fd(layers, x, eps = 1e-6, tol = 1e-5, training = False):
    r = np.random.RandomState(9).randn(*val(run(layers, x, training)).shape)
    run(layers, x, training)
    g = B.asarray(r, B.floatx())
    for l in reversed(layers):
        g = l.backward(g)
    gx = val(g)
    grads = {p.name: val(p.grad).copy() for l in layers for p in l.parameters() if p.grad is not None}

    def f(xx):
        return float((val(run(layers, xx, training)) * r).sum())

    num = np.zeros_like(x)
    for i in np.ndindex(*x.shape):
        xp = x.copy(); xp[i] += eps; xm = x.copy(); xm[i] -= eps
        num[i] = (f(xp) - f(xm)) / (2 * eps)
    assert np.abs(gx - num).max() / (1 + np.abs(num).max()) < tol
    for l in layers:
        for p in l.parameters():
            base = val(p.value).copy()
            ng = np.zeros_like(base)
            for i in np.ndindex(*base.shape):
                for sgn in (1, -1):
                    b = base.copy(); b[i] += sgn * eps
                    p.value = B.asarray(b, B.floatx())
                    ng[i] += sgn * f(x)
                ng[i] /= 2 * eps
            p.value = B.asarray(base, B.floatx())
            got = grads.get(p.name, np.zeros_like(base))
            assert np.abs(got - ng).max() / (1 + np.abs(ng).max()) < tol, p.name


def separated(layer, x, k, gap = 0.05):
    s = val(layer.gate_layer.forward(B.asarray(x, B.floatx())))
    srt = -np.sort(-s, axis = -1)
    return (srt[..., k - 1] - srt[..., k]).min() > gap if k else True


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('act', ['tanh', 'silu', 'sigmoid', 'relu'])
@pytest.mark.parametrize('E,k,units', [(5, 3, 1), (4, 2, 3), (6, 1, 2), (3, None, 2)])
def test_fd_other_configs(backend, act, E, k, units):
    use(backend)
    for seed in range(40):
        layer = build(MixtureOfExperts(E, top_k = k, units = units, activation = act), (2, 3))
        put(layer, rand_params(layer, seed))
        x = np.random.RandomState(seed + 100).randn(2, 2, 3) + 0.01
        if separated(layer, x, k):
            break
    else:
        pytest.fail('no tie-free point')
    chain_fd([layer], x)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('norm', ['layer', 'rms'])
def test_fd_two_stacked_moe_blocks_dropout_inference(backend, norm):
    use(backend)
    for seed in range(60):
        b1 = build(TransformerBlock(2, dropout = 0.3, normalization = norm, feed_forward = MixtureOfExperts(4, top_k = 2, units = 3)), (3, 4), 'b1')
        b2 = build(TransformerBlock(2, dropout = 0.3, normalization = norm, causal = True, feed_forward = MixtureOfExperts(3, units = 2)), (3, 4), 'b2')
        put(b1, rand_params(b1, seed, 0.5)); put(b2, rand_params(b2, seed + 1, 0.5))
        x = np.random.RandomState(seed + 50).randn(2, 3, 4)
        h = B.asarray(x, B.floatx())
        a = b1.attention_layer.forward(b1.norm_1_layer.forward(h, False), False)
        s = val(b1.feed_forward_layer.gate_layer.forward(b1.norm_2_layer.forward(h + a, False)))
        srt = -np.sort(-s, -1)
        if (srt[..., 1] - srt[..., 2]).min() > 0.05:
            break
    else:
        pytest.fail('no tie-free point')
    chain_fd([b1, b2], x)


# ---------------------------------------------------------------- modes and backends agree on a stacked model
def make_model(blocks = 2, k = 2, E = 4):
    m = Sequential(init_method = 'he_uniform')
    m.add(Embedding(6, 8, input_length = 5))
    m.add(PositionalEmbedding())
    for _ in range(blocks):
        m.add(TransformerBlock(2, causal = True, feed_forward = MixtureOfExperts(E, top_k = k, units = 6)))
    m.add(Dense(6))
    m.compile(loss = 'scce', optimizer = 'adam')
    return m


def set_by_formula(model):
    for p in model.parameters():
        seed = sum(ord(c) for c in p.name)
        n = int(np.prod(p.value.shape))
        a = np.random.RandomState(seed).uniform(-0.6, 0.6, n).reshape(tuple(p.value.shape))
        p.value = B.asarray(a, B.floatx())


def grads_for(backend, mode):
    use(backend, mode)
    m = make_model()
    set_by_formula(m)
    from ztlearn.differentiation import get_engine
    eng = get_engine()
    x = np.random.RandomState(3).randint(0, 6, (4, 5)).astype(np.int64)
    y = np.random.RandomState(4).randint(0, 6, (4, 5)).astype(np.int64)
    loss, _ = eng.gradients(m, m.objective, B.asarray(x, 'int64'), B.asarray(y, 'int64'))
    g = {p.name: val(p.grad).copy() for p in m.parameters() if p.grad is not None}
    names = [p.name for p in m.parameters()]
    for p in m.parameters():
        p.grad = None
    eng.release(m)
    return float(loss), g, names


def test_modes_backends_agree_stacked():
    pytest.importorskip('torch')
    ref_loss, ref, names = grads_for('numpy', 'manual')
    assert len(ref) == len(names)
    for backend, mode in [('numpy', 'auto'), ('torch', 'manual'), ('torch', 'auto')]:
        loss, g, nm = grads_for(backend, mode)
        assert nm == names
        assert abs(loss - ref_loss) < 1e-9
        for n in names:
            assert np.abs(g[n] - ref[n]).max() < 1e-8, (backend, mode, n)


# ---------------------------------------------------------------- gate_weights: untraced, copy, not saved
@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_gate_weights_untraced_copy_not_saved(backend, mode):
    use(backend, mode)
    m = make_model(blocks = 1)
    set_by_formula(m)
    x = np.random.RandomState(3).randint(0, 6, (4, 5)).astype(np.int64)
    y = np.random.RandomState(4).randint(0, 6, (4, 5)).astype(np.int64)
    moe = [l for l in m.all_layers() if isinstance(l, MixtureOfExperts)][0]
    assert moe.gate_weights is None
    m.train_on_batch(x, y)
    gw = moe.gate_weights
    assert gw is not None
    if backend == 'torch':
        assert not gw.requires_grad
    else:
        from ztlearn.autodiff.variable import Variable
        assert not isinstance(gw, Variable)
    assert gw.shape == (4, 5, 4)
    path = os.path.join(tempfile.mkdtemp(), 'w.npz')
    m.save_weights(path)
    keys = list(np.load(path, allow_pickle = False).keys())
    assert not any('gate_weights' in k for k in keys)
    B.set_differentiation('manual')
    xin = B.asarray(np.random.RandomState(1).randn(2, 5, 8), B.floatx())
    g = B.asarray(np.random.RandomState(2).randn(2, 5, 8), B.floatx())
    moe.forward(xin, True)
    a = val(moe.backward(g)).copy()
    pa = {p.name: val(p.grad).copy() for p in moe.parameters()}
    moe.forward(xin, True)
    gw = moe.gate_weights
    if backend == 'torch':
        gw.zero_()
    else:
        gw[...] = 0.0
    b = val(moe.backward(g))
    assert np.abs(a - b).max() == 0
    for p in moe.parameters():
        assert np.abs(pa[p.name] - val(p.grad)).max() == 0


# ---------------------------------------------------------------- persistence across backends
def test_fit_save_load_across_backends():
    pytest.importorskip('torch')
    x = np.random.RandomState(3).randint(0, 6, (16, 5)).astype(np.int64)
    y = x[:, ::-1].copy()
    use('numpy')
    m = make_model()
    m.fit(x, y, epochs = 2, batch_size = 8, verbose = False)
    path = os.path.join(tempfile.mkdtemp(), 'm.npz')
    m.save_weights(path, optimizer = True)
    p1 = np.asarray(m.predict(x))
    use('torch')
    m2 = make_model()
    m2.load_weights(path)
    p2 = np.asarray(m2.predict(x))
    assert np.abs(p1 - p2).max() < 1e-4
    use('numpy', floatx = 'float32')
    m3 = make_model()
    m3.load_weights(path)
    assert np.abs(np.asarray(m3.predict(x)) - p1).max() < 1e-4


# ---------------------------------------------------------------- freezing, other seq length, reuse, rebuild
@pytest.mark.parametrize('backend', BACKENDS)
def test_frozen_passes_gradient_and_keeps_weights(backend):
    use(backend)
    m = make_model(blocks = 1)
    set_by_formula(m)
    moe = [l for l in m.all_layers() if isinstance(l, MixtureOfExperts)][0]
    moe.trainable = False
    assert all(not p.trainable for p in moe.parameters()) and len(moe.parameters()) == 2 + 4 * 4
    before = {p.name: val(p.value).copy() for p in m.parameters()}
    x = np.random.RandomState(3).randint(0, 6, (8, 5)).astype(np.int64)
    m.train_on_batch(x, x[:, ::-1].copy())
    after = {p.name: val(p.value) for p in m.parameters()}
    moe_names = {p.name for p in moe.parameters()}
    for n in before:
        assert np.array_equal(before[n], after[n]) == (n in moe_names), n
    emb = [n for n in before if 'mbedding' in n][0]
    assert not np.array_equal(before[emb], after[emb])


@pytest.mark.parametrize('backend', BACKENDS)
def test_other_sequence_length_later_pass(backend):
    use(backend)
    layer = build(MixtureOfExperts(3, top_k = 2, units = 3), (4, 5))
    arrs = rand_params(layer)
    put(layer, arrs)
    for T in (4, 1, 9):
        x = np.random.RandomState(T).randn(2, T, 5)
        y = val(layer.forward(B.asarray(x, B.floatx())))
        ry, _ = ref_forward(arrs, 'lyr', x, 3, 2)
        assert np.abs(y - ry).max() < 1e-10
        assert val(layer.backward(B.asarray(np.ones_like(y), B.floatx()))).shape == x.shape


def test_reuse_instance_and_rebuild():
    use('numpy')
    moe = MixtureOfExperts(3, top_k = 2)
    b1 = build(TransformerBlock(2, feed_forward = moe), (3, 4), 'b1')
    with pytest.raises(Exception) as e1:
        build(TransformerBlock(2, feed_forward = moe), (3, 4), 'b2')
    print('reuse error:', type(e1.value).__name__, e1.value)
    b1.build((3, 4))
    names = [p.name for p in b1.parameters()]
    assert len(names) == len(set(names))
    x = np.random.RandomState(0).randn(2, 3, 4)
    assert val(b1.forward(B.asarray(x, B.floatx()))).shape == (2, 3, 4)


def test_one_expert_gate_gradient_zero_and_equal_expert():
    use('numpy')
    layer = build(MixtureOfExperts(1, units = 3), (3, 4))
    arrs = rand_params(layer)
    put(layer, arrs)
    x = np.random.RandomState(0).randn(2, 3, 4)
    y = val(layer.forward(B.asarray(x, B.floatx())))
    ry, _ = ref_forward(arrs, 'lyr', x, 1, None)
    assert np.abs(y - ry).max() < 1e-12
    layer.backward(B.asarray(np.random.randn(2, 3, 4), B.floatx()))
    for p in layer.parameters():
        if '/gate/' in p.name:
            assert np.abs(val(p.grad)).max() < 1e-12


def test_topk_equals_num_experts_same_as_none():
    use('numpy')
    a = build(MixtureOfExperts(4, units = 3), (3, 4)); b = build(MixtureOfExperts(4, top_k = 4, units = 3), (3, 4))
    arrs = rand_params(a); put(a, arrs); put(b, arrs)
    x = np.random.RandomState(0).randn(2, 3, 4)
    assert np.array_equal(val(a.forward(B.asarray(x, B.floatx()))), val(b.forward(B.asarray(x, B.floatx()))))


def test_error_observations():
    use('numpy')
    for kw in [dict(num_experts = 0), dict(num_experts = True), dict(num_experts = 2.0), dict(num_experts = 3, top_k = 4),
               dict(num_experts = 3, top_k = 0), dict(num_experts = 3, top_k = True), dict(num_experts = 3, units = 0),
               dict(num_experts = 3, activation = 'nope')]:
        with pytest.raises(ValueError):
            MixtureOfExperts(**kw)
    for kw in [dict(feed_forward = MixtureOfExperts), dict(feed_forward = 'x'), dict(feed_forward = 3),
               dict(feed_forward = MixtureOfExperts(2), units = 4), dict(feed_forward = MixtureOfExperts(2), activation = 'relu')]:
        with pytest.raises(ValueError):
            TransformerBlock(2, **kw)
    with pytest.raises(ValueError):
        build(TransformerBlock(2, feed_forward = Dense(7)), (3, 4))
    MixtureOfExperts(np.int64(3), top_k = np.int32(2))
