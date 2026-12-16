"""Verifier gap tests for FEAT-007."""
import os
import re
import tempfile

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.dl.models import GPT
from ztlearn.utils import CharTokenizer, next_token_pairs

BACKENDS = ['numpy']
try:
    import torch  # noqa: F401
    BACKENDS.append('torch')
except ImportError:
    pass


@pytest.fixture(autouse = True)
def state():
    b, m, f = B.get_backend(), B.get_differentiation(), B.floatx()
    yield
    B.set_backend(b); B.set_differentiation(m); B.set_floatx(f)


def setup(backend, floatx = 'float64', mode = 'manual'):
    B.set_backend(backend); B.set_differentiation(mode); B.set_floatx(floatx)
    B.seed(0)


def fixed(logits, vocab = None, max_length = 4, **kw):
    """ a GPT whose final Dense has zero weights and the given logits as bias """
    vocab = vocab or len(logits)
    m = GPT(vocab, max_length, 8, 1, 2, **kw)
    last = m.layers[-1]
    w, b = last.parameters()[0], last.parameters()[1]
    w.value = B.asarray(np.zeros(tuple(B.shape(w.value))), B.floatx())
    b.value = B.asarray(np.array(logits).reshape(tuple(B.shape(b.value))), B.floatx())
    return m


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('floatx', ['float32', 'float64'])
@pytest.mark.parametrize('logits,first', [([1, 1, 1, 1, 1], 0), ([0, 2, 2, 2, 1], 1), ([0, 0, 3, 3, 0], 2), ([3, 3, 3], 0), ([1, 2, 3, 3], 2)])
def test_greedy_first_index_on_ties(backend, floatx, logits, first):
    setup(backend, floatx)
    m = fixed(logits)
    out = m.generate([0, 1], 3, temperature = 0)
    assert list(out[2:]) == [first] * 3


@pytest.mark.parametrize('backend', BACKENDS)
def test_greedy_ties_float32_near_equal(backend):
    setup(backend, 'float32')
    m = fixed([0.1, 0.1 + 1e-9, 0.1, 0.0])  # equal after float32 rounding
    assert list(m.generate([0], 2, temperature = 0)[1:]) == [0, 0]


@pytest.mark.parametrize('backend', BACKENDS)
def test_topk_ties_at_kth_keep_all(backend):
    setup(backend)
    m = fixed([5, 2, 2, 2, 0, -1])
    B.seed(1)
    out = m.generate(np.zeros((400, 1), dtype = 'int64'), 1, temperature = 1.0, top_k = 2)
    seen = set(out[:, 1].tolist())
    assert seen == {0, 1, 2, 3}  # k-th (2nd) largest is 2, tied with two others: all kept


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('floatx', ['float32', 'float64'])
def test_zero_prob_never_drawn(backend, floatx):
    setup(backend, floatx)
    m = fixed([2, -50, 1, -80, 0])
    B.seed(3)
    out = m.generate(np.zeros((2000, 1), dtype = 'int64'), 3, temperature = 1.0, top_k = 3)
    assert set(out[:, 1:].ravel().tolist()) <= {0, 2, 4}


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('value', [0.0, 0.5, 1.0 - 1e-16, 1.0])
def test_uniform_edges(backend, value, monkeypatch):
    """ a draw of exactly 0 must not pick a probability 0 first token; a draw at the top picks the last kept """
    setup(backend)
    m = fixed([0, 5, 4, -9])  # top_k 2 keeps tokens 1 and 2; token 0 and 3 have probability 0
    import ztlearn.dl.models.gpt as g

    def fake(low, high, shape, dtype = None):
        return B.asarray(np.full(tuple(shape), value), dtype or B.floatx())
    monkeypatch.setattr(g.B, 'uniform', fake)
    out = m.generate([0], 1, temperature = 1.0, top_k = 2)
    assert int(out[1]) in (1, 2), (value, out)
    if value == 0.0:
        assert int(out[1]) == 1
    if value == 1.0 - 1e-16:
        assert int(out[1]) == 2
    if value == 1.0:  # outside [0, 1): the documented fallback takes the most probable kept token
        assert int(out[1]) == 1


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('floatx', ['float32', 'float64'])
@pytest.mark.parametrize('temp', [1e-300, 1e-30, 1e-10, 1e-3, 100.0, 1e6, 1e30, 1e300])
def test_extreme_temperatures_no_nan(backend, floatx, temp):
    setup(backend, floatx)
    m = fixed([3, 1, 0, 2, -1])
    B.seed(5)
    out = m.generate(np.zeros((50, 1), dtype = 'int64'), 2, temperature = temp)
    assert out.min() >= 0 and out.max() < 5
    if temp <= 1e-3:
        assert (out[:, 1:] == 0).all()


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('temp', [5e-324, 1e-320])
def test_subnormal_temperature(backend, temp):
    setup(backend, 'float32')
    m = fixed([3, 1, 0, 2, -1])
    out = m.generate(np.zeros((20, 1), dtype = 'int64'), 1, temperature = temp)
    assert (out[:, 1] == 0).all()


@pytest.mark.parametrize('backend', BACKENDS)
def test_long_prompt_learned(backend):
    setup(backend)
    m = GPT(7, 4, 8, 1, 2)
    p = np.arange(11) % 7
    out = m.generate(p, 3, temperature = 0)
    assert out.shape == (14,) and (out[:11] == p).all()
    seq = list(p)
    for _ in range(3):
        lg = B.to_numpy(m.forward(B.asarray(np.array([seq[-4:]]), 'int64'), training = False))[0, -1]
        seq.append(int(np.argmax(lg)))
    assert list(out) == seq


@pytest.mark.parametrize('backend', BACKENDS)
def test_rows_independent_greedy(backend):
    setup(backend)
    m = GPT(9, 5, 8, 2, 2)
    rng = np.random.RandomState(0)
    p = rng.randint(0, 9, (4, 3))
    both = m.generate(p, 8, temperature = 0)
    for i in range(4):
        assert (both[i] == m.generate(p[i], 8, temperature = 0)).all()
    q = p.copy(); q[1:] = rng.randint(0, 9, (3, 3))
    assert (m.generate(q, 8, temperature = 0)[0] == both[0]).all()


@pytest.mark.parametrize('backend', BACKENDS)
def test_validation_before_any_work(backend, monkeypatch):
    setup(backend)
    m = GPT(7, 4, 8, 1, 2)
    calls = {'f': 0, 'u': 0}
    orig_f = m.forward

    def spy(*a, **k):
        calls['f'] += 1
        return orig_f(*a, **k)
    monkeypatch.setattr(m, 'forward', spy)
    import ztlearn.dl.models.gpt as g
    orig_u = g.B.uniform

    def spyu(*a, **k):
        calls['u'] += 1
        return orig_u(*a, **k)
    monkeypatch.setattr(g.B, 'uniform', spyu)
    n = 2
    bad = [dict(tokens = [], max_new_tokens = n), dict(tokens = [[[1]]], max_new_tokens = n),
           dict(tokens = [1, 9], max_new_tokens = n), dict(tokens = [-1], max_new_tokens = n),
           dict(tokens = [1.5], max_new_tokens = n), dict(tokens = [1.0], max_new_tokens = n),
           dict(tokens = [True, False], max_new_tokens = n), dict(tokens = [1], max_new_tokens = -1),
           dict(tokens = [1], max_new_tokens = 2.0), dict(tokens = [1], max_new_tokens = True),
           dict(tokens = [1], max_new_tokens = n, temperature = -1), dict(tokens = [1], max_new_tokens = n, temperature = float('nan')),
           dict(tokens = [1], max_new_tokens = n, temperature = float('inf')), dict(tokens = [1], max_new_tokens = n, temperature = True),
           dict(tokens = [1], max_new_tokens = n, top_k = 0), dict(tokens = [1], max_new_tokens = n, top_k = 1.0),
           dict(tokens = [1], max_new_tokens = n, top_k = True), dict(tokens = [1, 2, 3], max_new_tokens = n, top_k = -3),
           dict(tokens = [[1, 2], [3]], max_new_tokens = n), dict(tokens = [[]], max_new_tokens = n),
           dict(tokens = 3, max_new_tokens = n), dict(tokens = 'abc', max_new_tokens = n),
           dict(tokens = None, max_new_tokens = n), dict(tokens = [1], max_new_tokens = n, temperature = 'a')]
    for kw in bad:
        with pytest.raises(ValueError):
            m.generate(**kw)
    assert calls == {'f': 0, 'u': 0}


@pytest.mark.parametrize('backend', BACKENDS)
def test_argument_observations(backend):
    """ spec section 15 leaves these untested: record what happens """
    setup(backend)
    m = GPT(7, 4, 8, 1, 2)
    res = {}

    def attempt(name, **kw):
        try:
            m.generate(**kw); res[name] = 'ok'
        except ValueError:
            res[name] = 'ValueError'
        except Exception as e:  # noqa
            res[name] = 'OTHER ' + type(e).__name__
    attempt('np_int_scalar_args', tokens = [1, 2], max_new_tokens = np.int64(2), top_k = np.int32(3), temperature = np.float32(0.5))
    attempt('np_float64_temp', tokens = [1, 2], max_new_tokens = 1, temperature = np.float64(0.0))
    attempt('uint8_prompt', tokens = np.array([1, 2], dtype = 'uint8'), max_new_tokens = 1)
    attempt('int_temperature', tokens = [1], max_new_tokens = 1, temperature = 2)
    attempt('tuple_prompt', tokens = (1, 2), max_new_tokens = 1)
    attempt('np_bool_arr', tokens = np.array([True, False]), max_new_tokens = 1)
    attempt('big_uint64', tokens = np.array([2 ** 63 + 5], dtype = 'uint64'), max_new_tokens = 1)
    attempt('np_float_prompt_integral', tokens = np.array([1.0, 2.0]), max_new_tokens = 1)
    attempt('ragged', tokens = [[1, 2], [3]], max_new_tokens = 1)
    attempt('str_temp', tokens = [1], max_new_tokens = 1, temperature = '1')
    print(res)
    assert res['np_int_scalar_args'] == 'ok'
    assert res['np_bool_arr'] == 'ValueError'
    print('big_uint64 ->', res['big_uint64'])
    assert res['ragged'] == 'ValueError'
    assert res['np_float_prompt_integral'] == 'ValueError'
    assert not any(v.startswith('OTHER') for k, v in res.items() if k != 'big_uint64'), res


@pytest.mark.parametrize('backend', BACKENDS)
def test_backend_array_prompt(backend):
    setup(backend)
    m = GPT(7, 4, 8, 1, 2)
    a = m.generate([1, 2, 3], 3, temperature = 0)
    b = m.generate(B.asarray(np.array([1, 2, 3]), 'int64'), 3, temperature = 0)
    assert (a == b).all() and b.dtype == np.int64 and isinstance(b, np.ndarray)


@pytest.mark.parametrize('backend', BACKENDS)
def test_generate_auto_mode_leaves_no_graph(backend):
    setup(backend, mode = 'auto')
    m = GPT(7, 4, 8, 1, 2, dropout = 0.2)
    before = [np.array(B.to_numpy(p.value)) for p in m.parameters()]
    out = m.generate([1, 2], 3, temperature = 0.7, top_k = 3)
    assert out.shape == (5,)
    for p, b in zip(m.parameters(), before):
        assert p.grad is None and (B.to_numpy(p.value) == b).all()
    if backend == 'torch':
        import torch
        for l in m.all_layers():
            for k, v in vars(l).items():
                if isinstance(v, torch.Tensor):
                    assert v.grad_fn is None, (l.name, k)
    m.compile(optimizer = 'adam')
    x, y = next_token_pairs(list(np.arange(30) % 7), 4)
    m.fit(x, y, epochs = 1, batch_size = 8, verbose = False)


def test_tokenizer_odd_characters():
    text = 'áé\ud800 \n\U0001F600z'  # combining marks, lone surrogate, emoji
    t = CharTokenizer(text)
    assert t.decode(t.encode(text)) == text
    assert t.vocab_size == len(set(text))
    assert t.encode('') == [] and t.decode([]) == ''
    one = CharTokenizer('aaaa')
    assert one.encode('aa') == [0, 0] and one.vocab_size == 1


@pytest.mark.parametrize('backend', BACKENDS)
def test_tokenizer_decode_inputs(backend):
    setup(backend)
    t = CharTokenizer('hello')
    assert t.decode(B.asarray(np.array([1, 0, 2, 2, 3]), 'int64')) == 'hello'
    assert t.decode(np.array([1, 0], dtype = 'uint8')) == 'he'
    for bad in ([4], [-1]):
        with pytest.raises(ValueError):
            t.decode(bad)


def test_decode_2d_observation():
    t = CharTokenizer('hello')
    try:
        print('2d ->', repr(t.decode([[1, 0], [2, 2]])))
    except ValueError:
        pass
    except Exception as e:
        # observation only (spec section 15: not tested, section 9 silent): record the exception type
        print('OBSERVATION decode 2-D raised', type(e).__name__)
        assert type(e).__name__ == 'TypeError'


def test_decode_nonint_and_encode_nonstr_observations():
    t = CharTokenizer('hello')
    for v in ([1.5], [1.0], ['a'], [None], [True]):
        try:
            print('decode', v, '->', repr(t.decode(v)))
        except ValueError:
            print('decode', v, 'ValueError')
        except Exception as e:
            print('decode', v, 'raised', type(e).__name__)
    for v in (5, None, ['h', 'e'], b'he'):
        try:
            print('encode', repr(v), '->', t.encode(v))
        except ValueError:
            print('encode', repr(v), 'ValueError')
        except Exception as e:
            print('encode', repr(v), 'raised', type(e).__name__)


@pytest.mark.parametrize('backend', BACKENDS)
def test_next_token_pairs_boundaries(backend):
    setup(backend)
    x, y = next_token_pairs([0, 1, 2, 3], 3)
    assert x.shape == (1, 3) and x.dtype == np.int64 and y.dtype == np.int64
    assert x.tolist() == [[0, 1, 2]] and y.tolist() == [[1, 2, 3]]
    x, y = next_token_pairs(list(range(6)), 3, step = 100)
    assert x.tolist() == [[0, 1, 2]]
    for n in range(2, 30):
        for L in range(1, 4):
            for s in range(1, 8):
                if n < L + 1:
                    continue
                tk = np.arange(n)
                x, y = next_token_pairs(B.asarray(tk, 'int64') if backend == 'torch' else tk, L, s)
                cnt = (n - L - 1) // s + 1
                assert x.shape == (cnt, L) == y.shape
                for i in range(cnt):
                    assert x[i].tolist() == tk[i * s:i * s + L].tolist()
                    assert y[i].tolist() == tk[i * s + 1:i * s + L + 1].tolist()
    for bad in [dict(length = 0), dict(length = 4.0), dict(length = True), dict(length = 2, step = 0),
                dict(length = 2, step = True), dict(length = 2, step = 1.0), dict(length = 5)]:
        with pytest.raises(ValueError):
            next_token_pairs([0, 1, 2, 3, 4], **bad)
    with pytest.raises(ValueError):
        next_token_pairs([0, 1, 2], 3)
    x, y = next_token_pairs([0, 1, 2, 3], np.int64(2), np.int32(1))
    assert x.shape == (2, 2)


@pytest.mark.parametrize('src,dst', [(s, d) for s in BACKENDS for d in BACKENDS])
def test_save_load_sinusoidal_rms(src, dst):
    setup(src)
    m = GPT(9, 6, 8, 2, 2, positional = 'sinusoidal', normalization = 'rms', layer_prefix = 'a_')
    p = np.array([[1, 2, 3], [4, 5, 6]])
    ref_logits = np.array(B.to_numpy(m.forward(B.asarray(p, 'int64'))))
    ref_gen = m.generate(p, 8, temperature = 0)
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, 'w.npz')
        m.save_weights(f)
        setup(dst)
        m2 = GPT(9, 6, 8, 2, 2, positional = 'sinusoidal', normalization = 'rms', layer_prefix = 'a_')
        m2.load_weights(f)
    assert np.abs(np.array(B.to_numpy(m2.forward(B.asarray(p, 'int64')))) - ref_logits).max() < 1e-12
    assert (m2.generate(p, 8, temperature = 0) == ref_gen).all()


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_two_models_different_prefix_train_together(backend, mode):
    setup(backend, mode = mode)
    a = GPT(7, 4, 8, 1, 2, layer_prefix = 'a_')
    b = GPT(7, 4, 8, 1, 2, layer_prefix = 'b_', positional = 'sinusoidal')
    x, y = next_token_pairs(list(np.arange(40) % 7), 4)
    for m in (a, b):
        m.compile(optimizer = 'adam')
    for _ in range(2):
        a.fit(x, y, epochs = 1, batch_size = 8, verbose = False)
        b.fit(x, y, epochs = 1, batch_size = 8, verbose = False)
    assert not {p.name for p in a.parameters()} & {p.name for p in b.parameters()}
    assert a.generate([1, 2], 2, temperature = 0).shape == (4,)


def test_errors_gpt_constructor():
    setup('numpy')
    for kw in [dict(vocab_size = 0), dict(max_length = 0), dict(embedding_dim = 0), dict(num_layers = 0), dict(num_heads = 0),
               dict(num_heads = 3), dict(vocab_size = True), dict(max_length = 4.0), dict(positional = 'x'), dict(normalization = 'batch')]:
        args = dict(vocab_size = 5, max_length = 4, embedding_dim = 8, num_layers = 1, num_heads = 2)
        args.update(kw)
        with pytest.raises(ValueError):
            GPT(**args)


def test_dropout_invalid_observation():
    setup('numpy')
    for d in (-0.1, 1.5, 'a', None):
        try:
            GPT(5, 4, 8, 1, 2, dropout = d)
            print('dropout', d, 'accepted')
        except ValueError:
            print('dropout', d, 'ValueError')
        except Exception as e:
            print('dropout', d, 'raised', type(e).__name__)


def test_no_test_input_special_casing():
    root = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'ztlearn')
    for f in ('dl/models/gpt.py', 'dl/models/decisions.py', 'utils/tokenizer.py'):
        src = open(os.path.join(root, f)).read()
        assert not re.search(r'pytest|FEAT-0|acceptance|hello', src), f
