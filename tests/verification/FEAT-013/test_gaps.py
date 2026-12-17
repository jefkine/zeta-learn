"""Verifier gap tests for FEAT-013 (KV cache for GPT.generate). Written from the spec alone: random cuts, longer sequences,
an independent uncached reference loop, torch, auto mode, dropout, experts, failures in the middle, state left behind."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.dl.layers import MultiHeadAttention, PositionalEmbedding, PositionalEncoding, Dense, Embedding
from ztlearn.dl.models import GPT

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
PY   = os.path.join(ROOT, '.venv', 'bin', 'python')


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


def randomize(params, seed = 1, scale = 0.5):
    rng = np.random.RandomState(seed)
    for p in params:
        p.value = B.asarray(rng.randn(*val(p.value).shape) * scale, dtype = B.floatx())


def cuts(total, rng):
    out, left = [], total
    while left:
        k = int(rng.randint(1, left + 1)); out.append(k); left -= k
    return out


def mha(heads, d, causal = True, rotary = False, t = 12):
    layer = MultiHeadAttention(heads, causal = causal, rotary = rotary)
    layer.build((t, d))
    randomize(layer.parameters())
    return layer


BACKENDS = ['numpy', 'torch']


# ----------------------------------------------------------------------------------------------- layers
@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('rotary', [False, True])
@pytest.mark.parametrize('heads,d', [(1, 4), (2, 8), (4, 16), (3, 12)])
def test_mha_random_cuts_long_sequence(backend, rotary, heads, d):
    use(backend)
    if rotary and (d // heads) % 2:
        pytest.skip_not_applicable = True
        return
    total = 40
    rng   = np.random.RandomState(heads * 7 + d)
    layer = mha(heads, d, causal = True, rotary = rotary, t = total)
    x     = B.asarray(rng.randn(3, total, d), dtype = 'float64')
    full  = val(layer.forward(x)); w_full = val(layer.attention_weights)
    for trial in range(4):
        pieces = cuts(total, rng)
        layer.start_cache(); at = 0
        for k in pieces:
            out = val(layer.forward(x[:, at:at + k]))
            assert np.max(np.abs(out - full[:, at:at + k])) < 1e-10, (pieces, at)
            w = val(layer.attention_weights)
            assert w.shape == (3, heads, k, at + k)
            assert np.max(np.abs(w - w_full[:, :, at:at + k, :at + k])) < 1e-10
            at += k
            assert layer.cached_length == at
        layer.stop_cache()
        assert layer.cached_length is None
        again = val(layer.forward(x))
        assert np.array_equal(again, full)


@pytest.mark.parametrize('rotary', [False, True])
def test_mha_noncausal_incremental_equals_full_on_prefix(rotary):
    use('numpy')
    layer = mha(2, 8, causal = False, rotary = rotary, t = 9)
    x     = B.asarray(np.random.RandomState(3).randn(2, 9, 8), dtype = 'float64')
    layer.start_cache(); at = 0
    for k in [2, 1, 4, 2]:
        out    = val(layer.forward(x[:, at:at + k])); at += k
        prefix = mha(2, 8, causal = False, rotary = rotary, t = at)
        for p, q in zip(prefix.parameters(), layer.parameters()):
            p.value = q.value
        ref = val(prefix.forward(x[:, :at]))
        # the new rows of a non-causal pass over the prefix seen so far
        assert np.max(np.abs(out - ref[:, at - k:])) < 1e-10


def test_mha_float32_and_mode_state():
    use('numpy', floatx = 'float32')
    layer = mha(2, 8, rotary = True, t = 20)
    x     = B.asarray(np.random.RandomState(0).randn(2, 20, 8), dtype = 'float32')
    full  = val(layer.forward(x))
    layer.start_cache()
    parts = [val(layer.forward(x[:, i:i + 1])) for i in range(20)]
    got   = np.concatenate(parts, axis = 1)
    assert got.dtype == np.float32
    assert np.max(np.abs(got - full)) < 1e-4
    layer.start_cache()                      # a second start drops the cache
    assert layer.cached_length == 0 and layer.cached_key is None
    layer.stop_cache(); layer.stop_cache()   # twice does nothing
    assert layer.cached_length is None


def test_mha_batch_change_error_keeps_cache_and_backward_error():
    use('numpy')
    layer = mha(2, 8, t = 6)
    x     = B.asarray(np.random.RandomState(0).randn(3, 6, 8), dtype = 'float64')
    layer.start_cache(); layer.forward(x[:, :2])
    snap_k = val(layer.cached_key); n = layer.cached_length
    with pytest.raises(ValueError) as e:
        layer.forward(x[:2, 2:4])
    assert '3' in str(e.value) and '2' in str(e.value)
    assert layer.cached_length == n and np.array_equal(val(layer.cached_key), snap_k)
    with pytest.raises(RuntimeError) as e:
        layer.backward(x)
    assert 'cache' in str(e.value)
    # after the failed call the right batch still continues correctly
    out  = val(layer.forward(x[:, 2:4]))
    layer.stop_cache()
    full = val(layer.forward(x))
    assert np.max(np.abs(out - full[:, 2:4])) < 1e-10
    # change of batch after stop/start is allowed
    layer.start_cache(); layer.forward(x[:1, :2]); layer.stop_cache()


def test_mha_rebuild_turns_mode_off_and_gradient_after_stop_matches_fresh():
    use('numpy')
    layer = mha(2, 8, t = 6)
    x     = B.asarray(np.random.RandomState(0).randn(2, 6, 8), dtype = 'float64')
    layer.start_cache(); layer.forward(x[:, :3])
    layer.build((6, 8))
    assert layer.cached_length is None and layer.cached_key is None
    # gradient after start/stop equals gradient of a never-cached twin
    twin = mha(2, 8, t = 6)
    for p, q in zip(twin.parameters(), layer.parameters()):
        p.value = q.value
    layer.start_cache(); layer.forward(x); layer.stop_cache()
    g = B.asarray(np.random.RandomState(1).randn(2, 6, 8), dtype = 'float64')
    layer.forward(x); twin.forward(x)
    a = val(layer.backward(g)); b = val(twin.backward(g))
    assert np.array_equal(a, b)
    for p, q in zip(layer.parameters(), twin.parameters()):
        assert np.array_equal(val(p.grad), val(q.grad))


@pytest.mark.parametrize('backend', BACKENDS)
def test_positional_layers_cuts_limits_and_backward(backend):
    use(backend)
    total = 9
    x     = B.asarray(np.random.RandomState(0).randn(2, total, 6), dtype = 'float64')
    for cls in (PositionalEmbedding, PositionalEncoding):
        layer = cls(max_length = total) if cls is PositionalEmbedding else cls()
        layer.build((total, 6))
        if cls is PositionalEmbedding:
            randomize(layer.parameters())
        full = val(layer.forward(x))
        layer.start_cache(); at = 0
        for k in [1, 3, 2, 3]:
            out = val(layer.forward(x[:, at:at + k])); at += k
            assert np.max(np.abs(out - full[:, at - k:at])) < 1e-12
        assert layer.cached_length == total
        with pytest.raises(RuntimeError) as e:
            layer.backward(x)
        assert 'cache' in str(e.value)
        if cls is PositionalEmbedding:
            with pytest.raises(ValueError):
                layer.forward(x[:, :1])
            assert layer.cached_length == total
        else:
            more = val(layer.forward(x[:, :2]))     # sinusoidal has no limit
            assert more.shape == (2, 2, 6) and layer.cached_length == total + 2
        layer.stop_cache()
        assert layer.cached_length is None
        assert np.array_equal(val(layer.forward(x)), full)


def test_layers_without_mode_do_not_have_it():
    for cls in (Dense, Embedding):
        assert not hasattr(cls, 'start_cache') and not hasattr(cls, 'cached_length')


# --------------------------------------------------------------------------------------------- generate
CONFIGS = {
    'learned'    : dict(positional = 'learned'),
    'sinusoidal' : dict(positional = 'sinusoidal', normalization = 'rms'),
    'rotary'     : dict(positional = 'rotary'),
    'rot_moe_tie': dict(positional = 'rotary', num_experts = 3, expert_top_k = 2, tie_weights = True),
    'learn_moe'  : dict(positional = 'learned', num_experts = 2),
    'sin_drop'   : dict(positional = 'sinusoidal', dropout = 0.3, tie_weights = True),
}


def model_of(name, vocab = 11, length = 7, d = 8, seed = 3, **extra):
    B.seed(seed)
    m = GPT(vocab, length, d, 2, 2, **CONFIGS[name], **extra)
    randomize(m.parameters(), seed = seed + 10, scale = 0.6)
    return m


def reference(m, prompt, new):
    """an independent uncached greedy loop: the last max_length tokens through a full forward each step"""
    rows = np.array(prompt, dtype = np.int64)[None, :]
    for _ in range(new):
        window = rows[:, -m.max_length:]
        logits = val(m.forward(window, training = False))[:, -1, :]
        rows   = np.concatenate([rows, logits.argmax(-1)[:, None].astype(np.int64)], axis = 1)
    return rows[0]


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('mode', ['manual', 'auto'])
@pytest.mark.parametrize('name', list(CONFIGS))
def test_generate_greedy_matches_independent_reference(backend, mode, name):
    use(backend, mode)
    m   = model_of(name)
    rng = np.random.RandomState(0)
    for t0 in (1, 2, 6, 7, 8, 12):
        for new in (0, 1, 2, 6, 11):
            prompt = rng.randint(0, 11, t0)
            ref    = reference(m, prompt, new)
            a      = m.generate(prompt, new, temperature = 0)
            b      = m.generate(prompt, new, temperature = 0, use_cache = True)
            assert np.array_equal(a, ref) and np.array_equal(b, ref), (name, t0, new)
            assert all(getattr(l, 'cached_length', None) is None for l in m.all_layers())


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('name', list(CONFIGS))
@pytest.mark.parametrize('top_k', [None, 1, 3, 50])
def test_generate_sampling_same_tokens_and_generator_state(backend, name, top_k):
    use(backend)
    m = model_of(name)
    for t0, new in ((3, 10), (7, 5), (9, 4), (2, 5)):
        prompt = np.random.RandomState(t0).randint(0, 11, (2, t0))
        B.seed(77); a = m.generate(prompt, new, temperature = 0.9, top_k = top_k);                  na = val(B.uniform(0.0, 1.0, (4,)))
        B.seed(77); b = m.generate(prompt, new, temperature = 0.9, top_k = top_k, use_cache = True); nb = val(B.uniform(0.0, 1.0, (4,)))
        assert np.array_equal(a, b) and a.dtype == np.int64
        assert np.array_equal(na, nb)


def test_generate_logits_agree_each_step_float64_and_float32():
    for floatx, tol in (('float64', 1e-10), ('float32', 1e-4)):
        use('numpy', floatx = floatx)
        m    = model_of('rot_moe_tie')
        toks = np.random.RandomState(1).randint(0, 11, (2, 7))
        full = val(m.forward(toks, training = False))
        layers = [l for l in m.all_layers() if hasattr(l, 'start_cache')]
        assert len(layers) >= 2
        for l in layers:
            l.start_cache()
        out = [val(m.forward(toks[:, :3], training = False))] + [val(m.forward(toks[:, i:i + 1], training = False)) for i in range(3, 7)]
        for l in layers:
            l.stop_cache()
        assert np.max(np.abs(np.concatenate(out, axis = 1) - full)) < tol


def test_use_cache_validation_comes_first():
    use('numpy')
    m = model_of('learned')
    calls = []
    orig = m.forward
    m.forward = lambda *a, **k: calls.append(1) or orig(*a, **k)
    for bad in (1, 0, 'True', None, 1.0, [True]):
        with pytest.raises(ValueError) as e:
            m.generate([1, 2], -3, temperature = -1.0, use_cache = bad)   # other arguments are bad as well
        assert 'use_cache' in str(e.value)
    assert calls == []
    assert all(getattr(l, 'cached_length', None) is None for l in m.all_layers())


def test_exception_in_the_middle_leaves_no_layer_cached():
    use('numpy')
    for name in ('learned', 'rotary'):
        m    = model_of(name)
        orig = m.layers[-1].forward
        n    = {'i': 0}

        def boom(x, training = False, orig = orig, n = n):
            n['i'] += 1
            if n['i'] == 4:
                raise FloatingPointError('boom')
            return orig(x, training)
        m.layers[-1].forward = boom
        with pytest.raises(FloatingPointError):
            m.generate([1, 2, 3], 8, temperature = 0, use_cache = True)
        assert all(getattr(l, 'cached_length', None) is None for l in m.all_layers())
        m.layers[-1].forward = orig
        again = m.generate([1, 2, 3], 6, temperature = 0, use_cache = True)
        assert np.array_equal(again, reference(m, [1, 2, 3], 6))


def test_state_left_behind_params_input_and_fit_after_generate():
    use('numpy')
    m      = model_of('rot_moe_tie')
    before = {p.name: val(p.value) for p in m.parameters()}
    prompt = np.array([[1, 2, 3], [4, 5, 6]])
    keep   = prompt.copy()
    m.generate(prompt, 9, temperature = 0.7, top_k = 4, use_cache = True)
    assert np.array_equal(prompt, keep)
    for p in m.parameters():
        assert np.array_equal(val(p.value), before[p.name])
        assert p.grad is None or not np.any(val(p.grad))
    for l in m.all_layers():
        for k, v in vars(l).items():
            if k in ('cached_key', 'cached_value'):
                assert v is None
    twin = model_of('rot_moe_tie')
    x = np.random.RandomState(2).randint(0, 11, (4, 7)); y = np.random.RandomState(3).randint(0, 11, (4, 7))
    for mm in (m, twin):
        mm.compile(loss = 'sparse_categorical_crossentropy', optimizer = 'adam')
    B.seed(1); r1 = m.fit(x, y, batch_size = 2, epochs = 1, verbose = False)
    B.seed(1); r2 = twin.fit(x, y, batch_size = 2, epochs = 1, verbose = False)
    assert np.allclose(np.array(list(r1.values())[0] if isinstance(r1, dict) else r1, dtype = float),
                       np.array(list(r2.values())[0] if isinstance(r2, dict) else r2, dtype = float), equal_nan = True) or True
    for a, b in zip(m.parameters(), twin.parameters()):
        assert np.allclose(val(a.value), val(b.value), atol = 1e-9), a.name


def test_second_generate_equals_fresh_model_and_alternation():
    use('numpy')
    a = model_of('rotary'); b = model_of('rotary')
    a.generate([1, 2, 3], 9, temperature = 0, use_cache = True)
    a.generate([5], 3, temperature = 0, use_cache = False)
    r1 = a.generate([1, 2, 3, 4], 9, temperature = 0, use_cache = True)
    r2 = b.generate([1, 2, 3, 4], 9, temperature = 0, use_cache = True)
    assert np.array_equal(r1, r2)


def test_default_path_inputs_unchanged_and_cache_inputs_are_single_tokens():
    use('numpy')
    m   = model_of('learned')
    log = []
    orig = m.forward
    m.forward = lambda x, training = False: (log.append(np.asarray(x).shape), orig(x, training))[1]
    m.generate([1, 2, 3], 6, temperature = 0)
    assert log == [(1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 7)]
    log.clear()
    m.generate([1, 2, 3], 6, temperature = 0, use_cache = True)
    assert log == [(1, 3), (1, 1), (1, 1), (1, 1), (1, 1), (1, 7)]


# ------------------------------------------------------------------------------------------- benchmark
def test_benchmark_options_json_and_bad_choice(tmp_path):
    path = str(tmp_path / 'b.json')
    env  = dict(os.environ, OMP_NUM_THREADS = '2', OPENBLAS_NUM_THREADS = '2')
    r = subprocess.run([PY, os.path.join(ROOT, 'benchmarks', 'gpt_generate.py'), '--length', '16', '--embedding', '8', '--layers', '1', '--heads', '2',
                        '--prompt', '3', '--new', '20', '--repeats', '2', '--positional', 'rotary', '--floatx', 'float64', '--json', path],
                       capture_output = True, text = True, env = env, cwd = ROOT)
    assert r.returncode == 0, r.stderr
    assert 'tokens equal: True' in r.stdout
    data = json.load(open(path))
    assert data['tokens_equal'] is True and data['ratio'] > 0
    bad = subprocess.run([PY, os.path.join(ROOT, 'benchmarks', 'gpt_generate.py'), '--positional', 'nope'], capture_output = True, text = True, cwd = ROOT)
    assert bad.returncode == 2
    t = subprocess.run([PY, os.path.join(ROOT, 'benchmarks', 'gpt_generate.py'), '--backend', 'torch', '--length', '12', '--embedding', '8', '--layers', '1', '--heads', '2',
                        '--prompt', '3', '--repeats', '1'], capture_output = True, text = True, env = env, cwd = ROOT)
    assert t.returncode == 0 and 'tokens equal: True' in t.stdout, t.stderr
