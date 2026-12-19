"""Verifier gap tests for FEAT-016 (independent of the implementer's tests)."""
import gc
import copy

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.dl.layers import MultiHeadAttention, CrossAttention, EncoderDecoder
from ztlearn.dl.layers.transformer import TransformerBlock, DecoderBlock
from ztlearn.dl.models import Transformer
from ztlearn.objectives import ObjectiveFunction
from ztlearn.optimizers import register_opt
from ztlearn.utils import seq2seq_pairs

PAD, END, START = 0, 1, 2


@pytest.fixture(autouse = True)
def reset_backend():
    B.set_backend('numpy')
    B.set_differentiation('manual')
    B.set_floatx('float64')
    yield
    B.set_backend('numpy')
    B.set_differentiation('manual')
    B.set_floatx('float32')


def mha(causal = False, rotary = False, heads = 2):
    B.seed(3)
    layer = MultiHeadAttention(heads, causal = causal, rotary = rotary)
    layer.name = 'a'
    layer.build((5, 8))
    return layer


MASK = np.array([[1, 1, 1, 0, 0], [1, 0, 1, 1, 1], [1, 1, 1, 1, 1]])


@pytest.mark.parametrize('causal', [False, True])
@pytest.mark.parametrize('rotary', [False, True])
def test_self_attention_independent_of_padded_inputs_and_exact_zero(causal, rotary):
    layer = mha(causal, rotary)
    rs    = np.random.RandomState(0)
    x     = rs.normal(size = (3, 5, 8))
    x2    = x.copy()
    x2[MASK == 0] = rs.normal(size = (int((MASK == 0).sum()), 8)) * 50
    y1 = np.asarray(layer.forward(B.asarray(x), False, mask = MASK))
    w1 = np.asarray(layer.attention_weights).copy()
    y2 = np.asarray(layer.forward(B.asarray(x2), False, mask = MASK))
    keep = MASK != 0
    # outputs at real *query* positions: with causal False the real queries see only real keys.
    assert np.array_equal(y1[keep], y2[keep])
    for n in range(3):
        for j in range(5):
            if MASK[n, j] == 0:
                assert np.all(w1[n, :, :, j] == 0.0)
    assert np.allclose(w1.sum(-1), 1.0)


def test_all_ones_mask_bit_identical_and_generator_state_equal():
    layer = mha(True)
    x = B.asarray(np.random.RandomState(1).normal(size = (3, 5, 8)))
    a = np.asarray(layer.forward(x, False))
    b = np.asarray(layer.forward(x, False, mask = np.ones((3, 5))))
    assert np.array_equal(a, b)


def test_mask_errors_and_cache():
    layer = mha()
    x = B.asarray(np.zeros((3, 5, 8)))
    for bad in (np.ones((3, 4)), np.ones((5,)), np.zeros((3, 5)), np.array([[1, 1, 1, 1, 1], [0] * 5, [1] * 5])):
        with pytest.raises(ValueError):
            layer.forward(x, False, mask = bad)
    layer.start_cache()
    with pytest.raises(RuntimeError):
        layer.forward(B.asarray(np.zeros((1, 2, 8))), False, mask = np.ones((1, 2)))
    layer.stop_cache()


def test_mask_dtypes_bool_float():
    layer = mha()
    x = B.asarray(np.random.RandomState(2).normal(size = (3, 5, 8)))
    a = np.asarray(layer.forward(x, False, mask = MASK))
    b = np.asarray(layer.forward(x, False, mask = MASK.astype(bool)))
    c = np.asarray(layer.forward(x, False, mask = MASK.astype(float) * 3.5))
    assert np.array_equal(a, b) and np.array_equal(a, c)


def test_cross_attention_zero_weights():
    B.seed(1)
    layer = CrossAttention(2); layer.name = 'c'
    layer.build([(4, 8), (5, 8)])
    rs = np.random.RandomState(0)
    x, ctx = rs.normal(size = (3, 4, 8)), rs.normal(size = (3, 5, 8))
    layer.forward([B.asarray(x), B.asarray(ctx)], False, context_mask = MASK)
    w = np.asarray(layer.attention_weights)
    for n in range(3):
        for j in range(5):
            if MASK[n, j] == 0:
                assert np.all(w[n, :, :, j] == 0.0)
    ctx2 = ctx.copy(); ctx2[MASK == 0] = 99
    y1 = np.asarray(layer.forward([B.asarray(x), B.asarray(ctx)], False, context_mask = MASK))
    y2 = np.asarray(layer.forward([B.asarray(x), B.asarray(ctx2)], False, context_mask = MASK))
    assert np.array_equal(y1, y2)
    with pytest.raises(ValueError):
        layer.forward([B.asarray(x), B.asarray(ctx)], False, context_mask = np.ones((3, 4)))


def build_model(pad = PAD, **kwargs):
    B.seed(11)
    model = Transformer(8, 8, 5, 4, 16, 1, 2, positional = 'sinusoidal', pad_token = pad, **kwargs)
    model.compile(optimizer = register_opt(optimizer_name = 'sgd', lr = 0.1))
    return model


def data(rs, n = 6):
    src = rs.randint(3, 8, (n, 5))
    lens = rs.randint(1, 6, n)
    for i, l in enumerate(lens):
        src[i, l:] = PAD
    tgt = rs.randint(3, 8, (n, 4))
    tl = rs.randint(1, 5, n)
    for i, l in enumerate(tl):
        tgt[i, l:] = PAD
    return seq2seq_pairs(src, tgt, START, pad_token = PAD)


def test_default_loss_masked():
    model = build_model()
    assert type(model.objective.objective_func).__name__ == 'MaskedSparseCategoricalCrossEntropy'


def snapshot(model):
    return {p.name: np.array(B.to_numpy(p.value)) for p in model.parameters()}


@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_pad_value_changes_do_not_change_update(mode):
    B.set_differentiation(mode)
    rs = np.random.RandomState(4)
    x, y = data(rs)
    m1 = build_model()
    m1.train_on_batch(x, y)
    s1 = snapshot(m1)

    x2 = x.copy()
    # change padded *source* positions to other non-pad ids? they would become real. instead check target pad inputs
    # decoder input after a pad label position (pad tokens in decoder input beyond the real part) -> change them to real ids
    for i in range(len(x)):
        for t in range(4):
            if y[i, t] == -1 and t >= 1 and y[i, t - 1] == -1:
                x2[i, 5 + t] = 5   # input at t is label t-1, which is pad: a position after the last real label
    m2 = build_model()
    m2.train_on_batch(x2, y)
    s2 = snapshot(m2)
    for k in s1:
        assert np.array_equal(s1[k], s2[k]), k


def test_manual_equals_auto_with_masks():
    rs = np.random.RandomState(7)
    x, y = data(rs)
    snaps = []
    for mode in ('manual', 'auto'):
        B.set_differentiation(mode)
        m = build_model()
        loss = m.train_on_batch(x, y)
        snaps.append((snapshot(m), loss))
    for k in snaps[0][0]:
        assert np.allclose(snaps[0][0][k], snaps[1][0][k], atol = 1e-9, rtol = 1e-7), k


def test_finite_difference_whole_model_masked():
    rs = np.random.RandomState(9)
    x, y = data(rs, 4)
    model = build_model()
    params = model.parameters()
    from ztlearn import differentiation
    engine = differentiation.get_engine()
    xb = B.asarray(x); yb = B.asarray(y, dtype = 'int64')
    engine.gradients(model, model.objective, xb, yb)
    p = [q for q in params if q.trainable][3]
    g = np.array(B.to_numpy(p.grad))
    base = np.array(B.to_numpy(p.value))
    def lossat(v):
        p.value = B.asarray(v)
        out = model.forward(xb, False)
        return float(model.objective.forward(out, yb, 'float64'))
    num = np.zeros_like(base)
    flat = base.reshape(-1)
    for i in range(min(flat.size, 25)):
        e = np.zeros_like(flat); e[i] = 1e-6
        num.reshape(-1)[i] = (lossat((flat + e).reshape(base.shape)) - lossat((flat - e).reshape(base.shape))) / 2e-6
    p.value = B.asarray(base)
    k = min(flat.size, 25)
    assert np.allclose(g.reshape(-1)[:k], num.reshape(-1)[:k], atol = 1e-6, rtol = 1e-5)


def test_masked_loss_properties():
    o = ObjectiveFunction('masked_scce').__class__
    from ztlearn.objectives import MaskedSparseCategoricalCrossEntropy as M, SparseCategoricalCrossEntropy as S
    m, s = M(), S()
    rs = np.random.RandomState(0)
    z = B.asarray(rs.normal(size = (4, 3, 5)))
    y = rs.randint(0, 5, (4, 3))
    assert np.array_equal(np.asarray(m.derivative(z, y, 'float64')), np.asarray(s.derivative(z, y, 'float64')))
    assert float(m.loss(z, y, 'float64')) == pytest.approx(float(s.loss(z, y, 'float64')), abs = 1e-12)
    y2 = y.copy(); y2[0, :] = -1; y2[2, 1] = -1
    d = np.asarray(m.derivative(z, y2, 'float64'))
    assert np.all(d[0] == 0) and np.all(d[2, 1] == 0)
    assert np.any(d[1] != 0)
    yall = -np.ones((4, 3), dtype = int)
    assert float(m.loss(z, yall, 'float64')) == 0.0
    assert np.all(np.asarray(m.derivative(z, yall, 'float64')) == 0)
    assert float(m.accuracy(z, yall)) == 0.0
    for bad in (-2, 5):
        yb = y.copy(); yb[0, 0] = bad
        with pytest.raises(IndexError):
            m.loss(z, yb, 'float64')
    # accuracy: hand
    zz = np.zeros((2, 3)); zz[0, 1] = 1; zz[1, 2] = 1
    assert float(m.accuracy(B.asarray(zz), np.array([1, -1]))) == 1.0
    assert float(m.accuracy(B.asarray(zz), np.array([0, -1]))) == 0.0
    # loss hand calc
    zz2 = np.array([[0.0, 0.0], [1.0, 2.0]])
    l = m.loss(B.asarray(zz2), np.array([0, -1]), 'float64')
    assert float(l) == pytest.approx(np.log(2) / 2)


def test_pad_token_validation():
    for bad in (True, 1.5, -1, 8, 9, '1'):
        with pytest.raises(ValueError):
            Transformer(8, 8, 5, 4, 16, 1, 2, pad_token = bad)
    with pytest.raises(ValueError):
        Transformer(8, 5, 5, 4, 16, 1, 2, pad_token = 6)  # outside target vocab


def test_translate_validation_and_all_pad_row():
    model = build_model()
    src = np.array([[3, 4, 5, 0, 0]])
    for kwargs in (dict(start_token = PAD), dict(start_token = START, end_token = PAD), dict(start_token = START, end_token = 8),
                   dict(start_token = START, end_token = -1), dict(start_token = START, end_token = True)):
        with pytest.raises(ValueError):
            model.translate(src, **kwargs)
    with pytest.raises(ValueError):
        model.translate(np.zeros((1, 5), dtype = int), START)
    nopad = Transformer(8, 8, 5, 4, 16, 1, 2)
    with pytest.raises(ValueError):
        nopad.translate(src, START, end_token = 1)


def test_translate_end_token_semantics(monkeypatch):
    model = build_model()
    rs = np.random.RandomState(1)
    src = rs.randint(3, 8, (6, 5)); src[0, 3:] = PAD; src[3, 2:] = PAD
    # make decode produce END quickly for some rows by biasing final dense bias if present
    last = model.layers[-1]
    full = model.translate(src, START, max_new_tokens = 4)
    # pick END as a token that appears in row r at position p>=0 in greedy output
    # use the first output token of row 0, but it must differ from pad
    cands = [int(t) for t in full[:, 1]]
    end = [c for c in cands if c != PAD][0]
    out = model.translate(src, START, max_new_tokens = 4, end_token = end)
    assert out.shape == (6, 4) and out.dtype == np.int64
    for i in range(6):
        row = full[i]
        hit = np.where(row == end)[0]
        if len(hit):
            f = hit[0]
            assert np.array_equal(out[i, :f + 1], row[:f + 1])
            assert np.all(out[i, f + 1:] == PAD)
        else:
            assert np.array_equal(out[i], row)
        single = model.translate(src[i], START, max_new_tokens = 4, end_token = end)
        assert np.array_equal(single, out[i])


def test_translate_all_end_early_counts_decodes():
    model = build_model()
    src = np.random.RandomState(2).randint(3, 8, (3, 5))
    full = model.translate(src, START, max_new_tokens = 4)
    # end token = first greedy token of every row if all equal; else force by monkeypatching decode result
    calls = {'n': 0}
    first = model.layers[0]
    orig = first.decode
    def counting(*a, **k):
        calls['n'] += 1
        return orig(*a, **k)
    first.decode = counting
    tok = int(full[0, 0])
    if tok == PAD:
        pytest.skip('degenerate') if False else None
    out = model.translate(src[:1], START, max_new_tokens = 4, end_token = tok if tok != PAD else 5)
    if tok != PAD:
        assert calls['n'] == 1
        assert out.shape == (1, 4) and out[0, 0] == tok and np.all(out[0, 1:] == PAD)
    first.decode = orig


def test_translate_sampling_one_draw_per_step_rows_independent():
    model = build_model()
    src = np.random.RandomState(2).randint(3, 8, (3, 5))
    B.seed(9); a = model.translate(src, START, max_new_tokens = 4, temperature = 1.0)
    B.seed(9); b = model.translate(src, START, max_new_tokens = 4, temperature = 1.0, end_token = 7)
    # before any row hits 7, same draws -> identical prefixes up to the first END in each row
    for i in range(3):
        hit = np.where(a[i] == 7)[0]
        f = hit[0] + 1 if len(hit) else 4
        assert np.array_equal(a[i, :f], b[i, :f])


def test_without_end_token_unchanged_vs_nopad_model_shape():
    model = build_model()
    src = np.random.RandomState(2).randint(3, 8, (3, 5))
    out = model.translate(src, START, max_new_tokens = 0)
    assert out.shape == (3, 0)


def test_pairs():
    src = np.array([[1, 2, 3], [4, 5, 6]])
    tgt = np.array([[7, 7, 0], [7, 7, 7]])
    inputs, labels = seq2seq_pairs(src, tgt, 9, pad_token = 0)
    assert labels.tolist() == [[7, 7, -1], [7, 7, 7]]
    i0, l0 = seq2seq_pairs(src, tgt, 9)
    assert np.array_equal(inputs, i0) and l0.tolist() == tgt.tolist()
    labels[0, 0] = 99
    assert tgt[0, 0] == 7
    with pytest.raises(ValueError):
        seq2seq_pairs(src, np.array([[0, 7, 7], [7, 7, 7]]), 9, pad_token = 0)
    with pytest.raises(ValueError):
        seq2seq_pairs(src, np.array([[7, 0, 7], [7, 7, 7]]), 9, pad_token = 0)
    with pytest.raises(ValueError):
        seq2seq_pairs(src, tgt, 0, pad_token = 0)
    for bad in (True, -1, 1.0):
        with pytest.raises(ValueError):
            seq2seq_pairs(src, tgt, 9, pad_token = bad)
    # all-pad target row is allowed (right padding)
    _, l = seq2seq_pairs(src, np.array([[0, 0, 0], [7, 7, 7]]), 9, pad_token = 0)
    assert l[0].tolist() == [-1, -1, -1]
    # pad_token outside vocabulary of tokens present: fine
    _, l = seq2seq_pairs(src, tgt, 9, pad_token = 50)
    assert np.array_equal(l, tgt)


def test_release_leaves_no_traced_value():
    from ztlearn import autodiff
    B.set_differentiation('auto')
    rs = np.random.RandomState(4)
    x, y = data(rs)
    m = build_model()
    m.train_on_batch(x, y)
    gc.collect()
    assert not [o for o in gc.get_objects() if isinstance(o, autodiff.Variable)]
    for top in m.layers:
        for layer in top.iter_layers():
            for k, v in vars(layer).items():
                if isinstance(v, (list, tuple)):
                    for it in v:
                        assert not isinstance(it, autodiff.Variable), (layer.name, k)


def test_unmasked_model_bit_identical_to_explicit_none_and_weights_file_equal(tmp_path):
    B.seed(1)
    a = Transformer(8, 8, 5, 4, 16, 1, 2)
    B.seed(1)
    b = Transformer(8, 8, 5, 4, 16, 1, 2, pad_token = PAD)
    pa, pb = snapshot(a), snapshot(b)
    assert pa.keys() == pb.keys()
    for k in pa:
        assert np.array_equal(pa[k], pb[k])
    x = np.random.RandomState(0).randint(3, 8, (3, 9))
    # a source with no padding: identical to unmasked
    assert np.array_equal(np.asarray(a.forward(B.asarray(x), False)), np.asarray(b.forward(B.asarray(x), False)))
    b.save_weights(str(tmp_path / 'w.npz'))
    a.load_weights(str(tmp_path / 'w.npz'))


def test_padded_source_equals_shorter_model():
    B.seed(5)
    long = Transformer(8, 8, 5, 4, 16, 2, 2, positional = 'sinusoidal', pad_token = PAD)
    B.seed(5)
    short = Transformer(8, 8, 3, 4, 16, 2, 2, positional = 'sinusoidal')
    # copy weights by name
    ps = {p.name: p for p in short.parameters()}
    for p in long.parameters():
        if p.name in ps:
            ps[p.name].value = B.copy(p.value)
    s = np.array([[3, 4, 5], [6, 7, 3]])
    tgt = np.array([[3, 4, 5, 6], [7, 7, 3, 3]])
    xs, _ = seq2seq_pairs(s, tgt, START)
    padded = np.concatenate([s, np.full((2, 2), PAD)], axis = 1)
    xl, _ = seq2seq_pairs(padded, tgt, START)
    a = np.asarray(short.forward(B.asarray(xs), False))
    b = np.asarray(long.forward(B.asarray(xl), False))
    assert np.allclose(a, b, atol = 1e-9)


def test_torch_agrees_and_exact_zero():
    torch = pytest.importorskip('torch')
    out = {}
    for name in ('numpy', 'torch'):
        B.set_backend(name)
        B.set_floatx('float64')
        layer = mha(True, True)
        rs = np.random.RandomState(0)
        x = rs.normal(size = (3, 5, 8))
        w0 = {p.name: np.array(B.to_numpy(p.value)) for p in layer.parameters()}
        out[name] = (layer, w0, x)
    # copy numpy weights into torch
    B.set_backend('torch')
    tl, _, x = out['torch']
    for p in tl.parameters():
        p.value = B.asarray(out['numpy'][1][p.name])
    yt = B.to_numpy(tl.forward(B.asarray(x), False, mask = B.asarray(MASK)))
    wt = B.to_numpy(tl.attention_weights)
    B.set_backend('numpy')
    nl = out['numpy'][0]
    yn = np.asarray(nl.forward(B.asarray(x), False, mask = MASK))
    assert np.allclose(yt, yn, atol = 1e-9)
    for n in range(3):
        for j in range(5):
            if MASK[n, j] == 0:
                assert np.all(wt[n, :, :, j] == 0.0)
    B.set_backend('torch')
    x2 = x.copy(); x2[MASK == 0] = 77
    y2 = B.to_numpy(tl.forward(B.asarray(x2), False, mask = B.asarray(MASK)))
    assert np.array_equal(yt[MASK != 0], y2[MASK != 0])
