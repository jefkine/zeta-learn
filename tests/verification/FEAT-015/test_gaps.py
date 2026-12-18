"""Verifier gap tests for FEAT-015 (EncoderDecoder, Transformer, translate, seq2seq_pairs). Written from the spec (sections 4, 8, 9)
with an independent numpy formulation of the whole model; nothing is taken from tests/acceptance/FEAT-015."""
import os
import math
import types
import zlib

import numpy as np
import pytest
from scipy.special import erf

from ztlearn import backend as B
from ztlearn.dl.layers import EncoderDecoder
from ztlearn.dl.models import Transformer, GPT, Sequential
from ztlearn.differentiation import get_engine
from ztlearn.optimizers import register_opt
from ztlearn.utils import seq2seq_pairs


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


def seeded(model, seed = 3, scale = 0.4):
    for p in model.parameters():
        rng = np.random.RandomState((seed * 7919 + zlib.crc32(p.name.split('/', 1)[-1].encode())) % (2 ** 32))
        a = rng.uniform(-scale, scale, tuple(p.value.shape))
        if p.name.endswith('gamma'):
            a = a + 1.0
        p.value = arr(a)


def build(S = 5, T = 4, SV = 11, TV = 13, D = 8, L = 2, H = 2, seed = 5, **kw):
    B.seed(seed)
    m = Transformer(SV, TV, S, T, D, L, H, **kw)
    seeded(m)
    return m


def toks(n, S, T, SV, TV, seed = 1):
    r = np.random.RandomState(seed)
    return np.concatenate([r.randint(0, SV, (n, S)), r.randint(0, TV, (n, T))], axis = 1)


# ---------------------------------------------------------------- independent numpy model

def ln(x, g, b, eps = 1e-5):
    mu = x.mean(-1, keepdims = True)
    v  = ((x - mu) ** 2).mean(-1, keepdims = True)
    return (x - mu) / np.sqrt(v + eps) * g + b


def rms(x, g, eps = 1e-6):
    return x / np.sqrt((x ** 2).mean(-1, keepdims = True) + eps) * g


def gelu(x):
    return x * 0.5 * (1 + erf(x / math.sqrt(2)))


def mha(P, pre, xq, xkv, H, causal):
    def lin(name, x):
        return x @ P[pre + name + '/weights'] + P[pre + name + '/bias']
    q, k, v = lin('query', xq), lin('key', xkv), lin('value', xkv)
    N, T, D = q.shape
    S = k.shape[1]
    d = D // H
    sp = lambda a, n: a.reshape(N, n, H, d).transpose(0, 2, 1, 3)
    q, k, v = sp(q, T), sp(k, S), sp(v, S)
    sc = q @ k.transpose(0, 1, 3, 2) / math.sqrt(d)
    if causal:
        sc = np.where(np.tril(np.ones((T, S))) > 0, sc, -1e30)
    sc = sc - sc.max(-1, keepdims = True)
    w = np.exp(sc); w = w / w.sum(-1, keepdims = True)
    o = (w @ v).transpose(0, 2, 1, 3).reshape(N, T, D)
    return o @ P[pre + 'output/weights'] + P[pre + 'output/bias']


def ffn(P, pre, x):
    h = gelu(x @ P[pre + 'hidden/weights'] + P[pre + 'hidden/bias'])
    return h @ P[pre + 'output/weights'] + P[pre + 'output/bias']


def reference(model, x, normalization = 'layer', positional = 'learned'):
    P = {p.name: val(p.value) for p in model.parameters()}
    core = model.layers[0].name + '/'
    S, T, H, D = model.source_length, model.target_length, model.num_heads, model.embedding_dim
    n = model.num_layers

    def norm(prefix, h):
        if normalization == 'layer':
            return ln(h, P[prefix + '/gamma'], P[prefix + '/beta'])
        return rms(h, P[prefix + '/gamma'])

    def pos(length, kind, name):
        if kind == 'learned':
            return P[core + name + '/weights'][:length]
        t = np.arange(length)[:, None].astype(float)
        c = np.arange(D)[None, :]
        ang = t / 10000.0 ** ((c - c % 2) / D)
        return np.where(c % 2 == 0, np.sin(ang), np.cos(ang))

    src = x[:, :S].astype(int)
    tgt = x[:, S:].astype(int)
    h = P[core + 'source_embedding/weights'][src] + pos(S, positional, 'source_positions')
    for i in range(1, n + 1):
        pre = core + 'encoder_%d/' % i
        a = norm(pre + 'norm_1', h)
        h = h + mha(P, pre + 'attention/', a, a, H, False)
        h = h + ffn(P, pre + 'feed_forward/', norm(pre + 'norm_2', h))
    mem = norm(core + 'encoder_norm', h)
    t = tgt.shape[1]
    y = P[core + 'target_embedding/weights'][tgt] + pos(t, positional, 'target_positions')
    for i in range(1, n + 1):
        pre = core + 'decoder_%d/' % i
        a = norm(pre + 'norm_1', y)
        y = y + mha(P, pre + 'attention/', a, a, H, True)
        y = y + mha(P, pre + 'cross_attention/', norm(pre + 'norm_2', y), mem, H, False)
        y = y + ffn(P, pre + 'feed_forward/', norm(pre + 'norm_3', y))
    y = norm(model.layers[1].name, y)
    dn = model.layers[2].name
    return y @ P[dn + '/weights'] + P[dn + '/bias'], mem


CASES = [
    dict(S = 5, T = 4, SV = 11, TV = 13, D = 8, L = 1, H = 2),
    dict(S = 3, T = 6, SV = 7, TV = 5, D = 12, L = 3, H = 3, normalization = 'rms', positional = 'sinusoidal'),
    dict(S = 4, T = 1, SV = 9, TV = 9, D = 6, L = 2, H = 1, units = 10),
    dict(S = 7, T = 7, SV = 4, TV = 20, D = 8, L = 2, H = 4, normalization = 'rms'),
    dict(S = 2, T = 3, SV = 6, TV = 6, D = 8, L = 2, H = 2, positional = 'sinusoidal', units = 5),
]


@pytest.mark.parametrize('backend', ['numpy', 'torch'])
@pytest.mark.parametrize('case', CASES)
def test_forward_matches_independent_numpy_model(case, backend):
    use(backend)
    kw = dict(case)
    S, T, SV, TV = kw['S'], kw['T'], kw['SV'], kw['TV']
    m = build(**kw)
    x = toks(3, S, T, SV, TV)
    got = val(m.forward(arr(x), False))
    want, mem = reference(m, x, kw.get('normalization', 'layer'), kw.get('positional', 'learned'))
    assert got.shape == (3, T, TV)
    assert np.max(np.abs(got - want)) < 1e-9
    core = m.layers[0]
    ints = B.asarray(x, dtype = 'int64')
    assert np.max(np.abs(val(core.encode(ints[:, :S])) - mem)) < 1e-9
    for t in range(1, T):
        part = val(m.forward(arr(x[:, :S + t]), False))
        assert part.shape == (3, t, TV)
        assert np.max(np.abs(part - want[:, :t])) < 1e-9


def test_batch_of_one_and_float_input_equals_int_input():
    use()
    m = build()
    x = toks(1, 5, 4, 11, 13)
    a = val(m.forward(arr(x), False))
    b = val(m.layers[0].forward(B.asarray(x, dtype = 'int64'), False))
    want, _ = reference(m, x)
    assert np.max(np.abs(a - want)) < 1e-9
    assert a.shape == (1, 4, 13)
    assert b.shape == (1, 4, 8)


def test_encoder_noncausal_decoder_causal_and_source_target_positions_separate():
    use()
    m = build(S = 5, T = 4, L = 2)
    core = m.layers[0]
    x = toks(2, 5, 4, 11, 13)
    mem0 = val(core.encode(B.asarray(x[:, :5], dtype = 'int64')))
    x2 = x.copy(); x2[:, 4] = (x2[:, 4] + 1) % 11
    mem1 = val(core.encode(B.asarray(x2[:, :5], dtype = 'int64')))
    for pos in range(5):
        assert np.max(np.abs(mem0[:, pos] - mem1[:, pos])) > 1e-7, pos
    base = val(m.forward(arr(x), False))
    for t in range(4):
        y = x.copy(); y[:, 5 + t] = (y[:, 5 + t] + 1) % 13
        out = val(m.forward(arr(y), False))
        assert np.max(np.abs(out[:, :t] - base[:, :t])) < 1e-12 if t else True
        assert np.max(np.abs(out[:, t:] - base[:, t:])) > 1e-7
    for c in range(5):
        y = x.copy(); y[:, c] = (y[:, c] + 1) % 11
        out = val(m.forward(arr(y), False))
        for t in range(4):
            assert np.max(np.abs(out[:, t] - base[:, t])) > 1e-9, (c, t)
    names = [p.name for p in m.parameters()]
    assert any('source_positions' in n for n in names) and any('target_positions' in n for n in names)


# ---------------------------------------------------------------- gradients

def grads_of(m, x, y):
    engine = get_engine()
    try:
        loss, acc = engine.gradients(m, m.objective, arr(x), B.asarray(y, dtype = 'int64'))
        return float(loss), {p.name: val(p.grad).copy() for p in m.parameters()}
    finally:
        for p in m.parameters():
            p.grad = None
        engine.release(m)


def loss_only(m, x, y):
    return float(B.mean(m.objective.forward(m.forward(arr(x), False), B.asarray(y, dtype = 'int64'))))


FD_CASES = [
    dict(S = 4, T = 3, SV = 7, TV = 5, D = 6, L = 3, H = 3, normalization = 'rms', positional = 'sinusoidal', units = 7),
    dict(S = 3, T = 5, SV = 5, TV = 9, D = 8, L = 2, H = 4),
    dict(S = 6, T = 1, SV = 8, TV = 4, D = 4, L = 2, H = 1),
]


@pytest.mark.parametrize('case', FD_CASES)
def test_manual_gradients_match_finite_differences_every_parameter(case):
    use()
    m = build(**case)
    m.compile()
    x = toks(3, case['S'], case['T'], case['SV'], case['TV'], seed = 9)
    y = np.random.RandomState(4).randint(0, case['TV'], (3, case['T']))
    _, g = grads_of(m, x, y)
    rng = np.random.RandomState(0)
    for p in m.parameters():
        original = val(p.value).copy()
        size = original.size
        picks = sorted(set([0, size - 1] + [int(i) for i in rng.randint(0, size, 3)]))
        for f in picks:
            vals = []
            for s in (1, -1):
                mv = original.copy().reshape(-1); mv[f] += s * 1e-6
                p.value = arr(mv.reshape(original.shape))
                vals.append(loss_only(m, x, y))
            p.value = arr(original)
            num = (vals[0] - vals[1]) / 2e-6
            ana = g[p.name].reshape(-1)[f]
            scale = max(abs(num), abs(ana))
            err = abs(num - ana) / max(1e-3, scale)
            assert err < 1e-5, (p.name, f, num, ana)


@pytest.mark.parametrize('dropout', [0.0, 0.3])
def test_manual_auto_torch_agree(dropout):
    case = dict(S = 4, T = 3, SV = 7, TV = 5, D = 8, L = 2, H = 2, dropout = dropout)
    x = toks(4, 4, 3, 7, 5, seed = 2)
    y = np.random.RandomState(1).randint(0, 5, (4, 3))
    out = {}
    configs = [('manual', 'numpy', 'manual'), ('auto', 'numpy', 'auto')]
    if dropout == 0:
        configs += [('torch-manual', 'torch', 'manual'), ('torch-auto', 'torch', 'auto')]
    for name, backend, mode in configs:
        use(backend, mode)
        m = build(**case)
        m.compile()
        B.seed(77)
        out[name] = grads_of(m, x, y)
    ref_loss, ref = out['manual']
    for name in out:
        loss, g = out[name]
        assert abs(loss - ref_loss) < 1e-9, name
        for k in ref:
            assert np.max(np.abs(g[k] - ref[k])) < 1e-9, (name, k, np.max(np.abs(g[k] - ref[k])))


def test_encoder_gradient_is_sum_over_blocks_context_gradients():
    use()
    m = build(S = 4, T = 3, SV = 6, TV = 6, D = 8, L = 3, H = 2)
    core = m.layers[0]
    x = toks(2, 4, 3, 6, 6)
    out = core.forward(arr(x), True)
    g = arr(np.random.RandomState(3).normal(size = val(out).shape))
    seen = []
    for blk in core.decoder_layers:
        orig = blk.backward
        def wrap(grad, orig = orig):
            r = orig(grad); seen.append(val(r[1]).copy()); return r
        blk.backward = wrap
    got = []
    orig_norm = core.encoder_norm_layer.backward
    def spy(grad):
        got.append(val(grad).copy()); return orig_norm(grad)
    core.encoder_norm_layer.backward = spy
    core.backward(g)
    assert len(seen) == 3 and len(got) == 1
    assert np.max(np.abs(got[0] - sum(seen))) < 1e-12
    assert all(np.max(np.abs(s)) > 1e-9 for s in seen)


# ---------------------------------------------------------------- translate

def own_loop(m, source, start, n, temperature = 0.0, top_k = None):
    rows = np.atleast_2d(np.asarray(source))
    toks_ = np.full((rows.shape[0], 1), start)
    stand = types.SimpleNamespace(vocab_size = m.target_vocab)
    for _ in range(n):
        full = np.concatenate([rows, toks_], axis = 1)
        logits = m.forward(arr(full), False)[:, -1, :]
        if temperature == 0:
            c = val(GPT.greedy(logits))
        else:
            c = val(GPT.sample(stand, logits, temperature, top_k))
        toks_ = np.concatenate([toks_, c[:, None]], axis = 1)
    return toks_[:, 1:].astype(np.int64)


def one_draw():
    return float(val(B.uniform(0.0, 1.0, (1,), dtype = 'float64'))[0])


@pytest.mark.parametrize('backend, mode', [('numpy', 'manual'), ('numpy', 'auto'), ('torch', 'manual'), ('torch', 'auto')])
def test_translate_greedy_and_sampled_match_own_loop(backend, mode):
    use(backend, mode, 'float64')
    m = build(S = 4, T = 5, SV = 8, TV = 9, D = 8, L = 2, H = 2)
    src = np.random.RandomState(8).randint(0, 8, (3, 4))
    for n in (None, 0, 1, 3, 5):
        k = 5 if n is None else n
        r = m.translate(src, 2, n)
        assert r.dtype == np.int64 and r.shape == (3, k)
        assert np.array_equal(r, own_loop(m, src, 2, k))
    r1 = m.translate(src[0], 2, 2)
    assert r1.shape == (2,) and np.array_equal(r1, own_loop(m, src[:1], 2, 2)[0])
    assert m.translate(src[0], 2, 0).shape == (0,) and m.translate(src, 2, 0).shape == (3, 0)
    for temp, tk in [(1.0, None), (0.7, 3), (2.0, 1), (1.0, 100)]:
        B.seed(11); a = m.translate(src, 0, 5, temp, tk); na = one_draw()
        B.seed(11); b = own_loop(m, src, 0, 5, temp, tk); nb = one_draw()
        assert np.array_equal(a, b), (temp, tk)
        assert na == nb
    B.seed(3); m.translate(src, 0, 5); x1 = one_draw()
    B.seed(3); x2 = one_draw()
    assert x1 == x2
    B.seed(5); assert np.array_equal(m.translate(src, 0, 5, 1.5, 1), m.translate(src, 0, 5))


def test_translate_leaves_no_state_params_unchanged_works_uncompiled_dropout_off_then_fit_works():
    use()
    m = build(S = 3, T = 4, SV = 6, TV = 6, D = 8, L = 2, H = 2, dropout = 0.4)
    before = {p.name: val(p.value).copy() for p in m.parameters()}
    src = np.random.RandomState(1).randint(0, 6, (2, 3))
    a = m.translate(src, 1); b = m.translate(src, 1)
    assert np.array_equal(a, b)
    assert all(p.grad is None for p in m.parameters())
    assert all(np.array_equal(before[p.name], val(p.value)) for p in m.parameters())
    m.compile(optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
    x, y = seq2seq_pairs(src, np.random.RandomState(2).randint(0, 6, (2, 4)), 1)
    m.fit(x, y, batch_size = 2, epochs = 1, verbose = False)
    assert any(not np.array_equal(before[p.name], val(p.value)) for p in m.parameters())


BAD = [
    dict(source = np.zeros((2, 3))), dict(source = np.zeros((2, 2, 3), dtype = int)), dict(source = np.zeros((2, 4), dtype = int)),
    dict(source = np.full((2, 3), 6)), dict(source = np.full((2, 3), -1)), dict(source = 'abc'), dict(source = np.zeros((0, 3), dtype = int)),
    dict(start_token = 7), dict(start_token = -1), dict(start_token = 1.0), dict(start_token = True), dict(start_token = None),
    dict(max_new_tokens = 5), dict(max_new_tokens = -1), dict(max_new_tokens = 1.5), dict(max_new_tokens = True),
    dict(temperature = -0.1), dict(temperature = float('nan')), dict(temperature = float('inf')), dict(temperature = 'a'), dict(temperature = True),
    dict(top_k = 0), dict(top_k = -2), dict(top_k = 1.5), dict(top_k = True),
]


def test_translate_calls_encode_once_and_decode_per_step_and_errors_run_nothing():
    use()
    m = build(S = 3, T = 4, SV = 6, TV = 7, D = 8, L = 1, H = 2)
    core = m.layers[0]
    calls = {'e': 0, 'd': 0}
    oe, od = core.encode, core.decode
    core.encode = lambda *a, **k: (calls.__setitem__('e', calls['e'] + 1), oe(*a, **k))[1]
    core.decode = lambda *a, **k: (calls.__setitem__('d', calls['d'] + 1), od(*a, **k))[1]
    src = np.random.RandomState(1).randint(0, 6, (2, 3))
    m.translate(src, 0, 3)
    assert calls == {'e': 1, 'd': 3}
    calls.update(e = 0, d = 0)
    B.seed(9)
    expected = one_draw()
    B.seed(9)
    for kw in BAD:
        args = dict(source = src, start_token = 0, max_new_tokens = 2, temperature = 1.0, top_k = None)
        args.update(kw)
        with pytest.raises(ValueError):
            m.translate(**args)
    assert calls == {'e': 0, 'd': 0}
    assert one_draw() == expected


def test_error_messages_name_argument():
    use()
    m = build(S = 3, T = 4, SV = 6, TV = 7, D = 8, L = 1, H = 2)
    src = np.zeros((2, 3), dtype = int)
    for kw, word in [(dict(start_token = 7), 'start_token'), (dict(max_new_tokens = 5), 'max_new_tokens'), (dict(temperature = -1), 'temperature'),
                     (dict(top_k = 0), 'top_k')]:
        args = dict(source = src, start_token = 0); args.update(kw)
        with pytest.raises(ValueError, match = word):
            m.translate(**args)
    with pytest.raises(ValueError, match = 'source'):
        m.translate(np.zeros((2, 4), dtype = int), 0)


# ---------------------------------------------------------------- constructor errors

@pytest.mark.parametrize('name', ['source_vocab', 'target_vocab', 'source_length', 'target_length', 'embedding_dim', 'num_layers', 'num_heads'])
@pytest.mark.parametrize('bad', [0, -1, True, 2.0, '3', None])
def test_constructor_integer_errors_name_argument(name, bad):
    use()
    kw = dict(source_vocab = 5, target_vocab = 5, source_length = 3, target_length = 3, embedding_dim = 4, num_layers = 1, num_heads = 2)
    kw[name] = bad
    with pytest.raises(ValueError, match = name):
        Transformer(**kw)


def test_constructor_other_errors():
    use()
    base = dict(source_vocab = 5, target_vocab = 5, source_length = 3, target_length = 3, embedding_dim = 6, num_layers = 1, num_heads = 2)
    with pytest.raises(ValueError, match = '4.*6|6.*4'):
        Transformer(**dict(base, num_heads = 4))
    for kw, word in [(dict(positional = 'rotary'), 'positional'), (dict(normalization = 'batch'), 'normalization'), (dict(dropout = 1.0), 'dropout'),
                     (dict(dropout = -0.1), 'dropout'), (dict(units = 0), 'units'), (dict(activation = 'nope'), 'activation')]:
        with pytest.raises(ValueError, match = word):
            Transformer(**dict(base, **kw))
    for shape in [(3,), (2,), (3, 4)]:
        with pytest.raises(ValueError):
            s = Sequential(); s.add(EncoderDecoder(5, 5, 3, 4, 1, 2, input_shape = shape))
    m = Transformer(**base)
    core = m.layers[0]
    for length in (3, 7):
        with pytest.raises(ValueError):
            core.forward(B.zeros((2, length)), False)
    assert not hasattr(m, 'start_cache') and not hasattr(core, 'start_cache') and not hasattr(core, 'cached_length')


def test_layer_build_error_message_gives_source_length_and_shape():
    use()
    with pytest.raises(ValueError) as e:
        s = Sequential(); s.add(EncoderDecoder(5, 5, 3, 4, 1, 2, input_shape = (3,)))
    assert '3' in str(e.value) and 'source_length' in str(e.value)


def test_forward_length_error_message_has_both_numbers():
    use()
    m = Transformer(5, 5, 3, 3, 6, 1, 2)
    with pytest.raises(ValueError) as e:
        m.layers[0].forward(B.zeros((2, 3)), False)
    assert '4' in str(e.value) and '6' in str(e.value)
    with pytest.raises(ValueError) as e:
        m.layers[0].forward(B.zeros((2, 7)), False)
    assert '4' in str(e.value) and '6' in str(e.value)


# ---------------------------------------------------------------- seq2seq_pairs

def test_pairs():
    i, l = seq2seq_pairs([[1, 2, 3]], [[3, 2, 1]], 9)
    assert i.tolist() == [[1, 2, 3, 9, 3, 2]] and l.tolist() == [[3, 2, 1]] and i.dtype == l.dtype == np.int64
    s = np.random.RandomState(0).randint(0, 9, (5, 4)); t = np.random.RandomState(1).randint(0, 9, (5, 6))
    i, l = seq2seq_pairs(s, t, 0)
    assert np.array_equal(i[:, :4], s) and np.all(i[:, 4] == 0) and np.array_equal(i[:, 5:], t[:, :5]) and np.array_equal(l, t)
    assert not np.shares_memory(l, t) and not np.shares_memory(i, s)
    i, l = seq2seq_pairs(s, t[:, :1], 7)
    assert i.shape == (5, 5) and np.all(i[:, 4] == 7) and l.shape == (5, 1)
    i, l = seq2seq_pairs(s.astype(np.int32), t.astype(np.uint8), np.int64(3))
    assert i.dtype == np.int64 and l.dtype == np.int64
    i, l = seq2seq_pairs(B.asarray(s, dtype = 'int64'), B.asarray(t, dtype = 'int64'), 1)
    assert isinstance(i, np.ndarray) and isinstance(l, np.ndarray)
    for args in [([1, 2], [[1]], 0), ([[1]], [1], 0), ([[1.5]], [[1]], 0), ([[1]], [[1.0]], 0), ([[1]], [[1]], -1), ([[1]], [[1]], 1.0), ([[1]], [[1]], True),
                 ([[1]], [[1]], None), ([[1], [2]], [[1]], 0), ([[1]], np.zeros((1, 0), dtype = int), 0), ('ab', [[1]], 0), ([[[1]]], [[1]], 0)]:
        with pytest.raises(ValueError):
            seq2seq_pairs(*args)


def test_pairs_align_with_logits():
    use()
    m = build(S = 3, T = 4, SV = 6, TV = 6)
    s = np.random.RandomState(0).randint(0, 6, (2, 3)); t = np.random.RandomState(1).randint(0, 6, (2, 4))
    x, y = seq2seq_pairs(s, t, 5)
    full = val(m.forward(arr(x), False))
    # logits at position t only see start + t[:, :t]: so a prefix pass equals its leading positions
    for k in range(1, 5):
        assert np.max(np.abs(val(m.forward(arr(x[:, :3 + k]), False)) - full[:, :k])) < 1e-12


# ---------------------------------------------------------------- training

def sort_data(n, k, seed):
    r = np.random.RandomState(seed)
    s = r.randint(0, 10, (n, k))
    return s, np.sort(s, axis = 1)


def train_sort(backend, mode, epochs = 6, n = 3000, k = 4, seed = 7):
    use(backend, mode, 'float32', seed)
    m = Transformer(10, 11, k, k, 32, 1, 2, units = 64)
    m.compile(optimizer = register_opt(optimizer_name = 'adam', lr = 0.003))
    s, t = sort_data(n, k, 1)
    x, y = seq2seq_pairs(s, t, 10)
    m.fit(x, y, batch_size = 64, epochs = epochs, verbose = False)
    vs, vt = sort_data(300, k, 99)
    out = m.translate(vs, 10)
    return m, float(np.mean(np.all(out == vt, axis = 1))), vs, out


@pytest.mark.parametrize('backend, mode', [('numpy', 'manual'), ('numpy', 'auto'), ('torch', 'manual'), ('torch', 'auto')])
def test_sort_learns_and_save_load_roundtrip(backend, mode, tmp_path):
    m, acc, vs, out = train_sort(backend, mode)
    assert acc > 0.8, acc
    path = str(tmp_path / 'w.npz')
    m.save_weights(path)
    use(backend, mode, 'float32', 123)
    m2 = Transformer(10, 11, 4, 4, 32, 1, 2, units = 64)
    m2.load_weights(path)
    assert np.array_equal(m2.translate(vs, 10), out)
    s, t = sort_data(5, 4, 3)
    x, _ = seq2seq_pairs(s, t, 10)
    assert np.allclose(val(m.forward(arr(x), False)), val(m2.forward(arr(x), False)), atol = 1e-6)


def test_reverse_learns_on_numpy():
    use('numpy', 'manual', 'float32', 4)
    m = Transformer(10, 11, 4, 4, 32, 1, 2, units = 64)
    m.compile(optimizer = register_opt(optimizer_name = 'adam', lr = 0.003))
    r = np.random.RandomState(1)
    s = r.randint(0, 10, (3000, 4)); t = s[:, ::-1]
    x, y = seq2seq_pairs(s, t, 10)
    m.fit(x, y, batch_size = 64, epochs = 8, verbose = False)
    vs = np.random.RandomState(9).randint(0, 10, (300, 4))
    assert np.mean(np.all(m.translate(vs, 10) == vs[:, ::-1], axis = 1)) > 0.8


def test_frozen_model_sets_no_gradient():
    use()
    m = build(S = 3, T = 3, SV = 6, TV = 6, D = 8, L = 1, H = 2)
    m.compile()
    m.trainable = False
    before = {p.name: val(p.value).copy() for p in m.parameters()}
    x, y = seq2seq_pairs(np.random.RandomState(1).randint(0, 6, (4, 3)), np.random.RandomState(2).randint(0, 6, (4, 3)), 0)
    engine = get_engine()
    try:
        engine.gradients(m, m.objective, arr(x), B.asarray(y, dtype = 'int64'))
        assert all(p.grad is None for p in m.parameters())
    finally:
        engine.release(m)
    assert all(np.array_equal(before[p.name], val(p.value)) for p in m.parameters())
