"""Verifier gap tests for FEAT-011 (TiedDense, GPT tie_weights)."""
import gc
import importlib.util
import os
import subprocess

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn import autodiff
from ztlearn.differentiation import get_engine
from ztlearn.dl.layers import Embedding, TiedDense, Dense, LayerNormalization
from ztlearn.dl.models import GPT, Sequential

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
PY = os.path.join(ROOT, '.venv', 'bin', 'python')
V, D, T, N = 7, 4, 5, 3


@pytest.fixture(autouse = True)
def restore():
    yield
    B.set_backend('numpy'); B.set_floatx('float32'); B.set_differentiation('manual')


def use(name, mode = 'manual', floatx = 'float64'):
    if name == 'torch':
        pytest.importorskip('torch')
    B.set_backend(name); B.set_floatx(floatx); B.set_differentiation(mode); B.seed(5)


def val(x):
    return np.asarray(B.to_numpy(x))


def build(n_tied = 1, middle = 'dense', prefix = ''):
    m = Sequential(init_method = 'glorot_uniform', layer_prefix = prefix)
    e = Embedding(V, D, input_length = T)
    m.add(e)
    if middle == 'dense':
        m.add(Dense(D))
    elif middle == 'ln':
        m.add(LayerNormalization())
    tied = []
    for i in range(n_tied):
        if i:
            m.add(Dense(D))
        t = TiedDense(e); m.add(t); tied.append(t)
    m.compile('sparse_categorical_crossentropy', 'sgd')
    return m, e, tied


def data(seed = 0, repeated = True):
    rng = np.random.RandomState(seed)
    x = rng.randint(0, V - 1, size = (N, T))          # token V-1 never occurs
    if repeated:
        x[:, 1] = x[:, 0]
    y = rng.randint(0, V, size = (N, T))
    return x, y


def grads(m, x, y):
    eng = get_engine()
    loss, acc = eng.gradients(m, m.objective, x, y)
    g = {p.name: val(p.grad).copy() for p in m.parameters() if p.grad is not None}
    for p in m.parameters():
        p.grad = None
    eng.release(m)
    return loss, g


def set_weights(m, seed = 1):
    rng = np.random.RandomState(seed)
    for p in m.parameters():
        p.value = B.asarray(rng.randn(*val(p.value).shape) * 0.5, dtype = 'float64')


def loss_at(m, x, y):
    out = m.forward(x, training = True)
    return float(B.mean(m.objective.forward(out, y)))


def set_named(m, name, arr):
    for p in m.parameters():
        if p.name == name:
            p.value = B.asarray(arr, dtype = 'float64')


@pytest.mark.parametrize('backend', ['numpy', 'torch'])
@pytest.mark.parametrize('middle', ['dense', 'ln', None])
@pytest.mark.parametrize('n_tied', [1, 2])
def test_gradient_modes_and_fd(backend, middle, n_tied):
    use(backend)
    m, e, tied = build(n_tied, middle)
    set_weights(m)
    x, y = data()
    res = {}
    for mode in ('manual', 'auto'):
        B.set_differentiation(mode)
        res[mode] = grads(m, x, y)
    assert abs(res['manual'][0] - res['auto'][0]) < 1e-10
    for k in res['manual'][1]:
        np.testing.assert_allclose(res['manual'][1][k], res['auto'][1][k], atol = 1e-10, rtol = 1e-9)
    B.set_differentiation('manual')
    gE = res['manual'][1][e.weights.name]
    assert np.abs(gE[V - 1]).max() > 0                  # unused token still gets output-side gradient
    base = val(e.weights.value).copy()
    for (i, j) in [(0, 0), (V - 1, 1), (3, 2), (int(x[0, 0]), 3)]:
        h = 1e-6
        p = base.copy(); p[i, j] += h
        set_named(m, e.weights.name, p); lp = loss_at(m, x, y)
        q = base.copy(); q[i, j] -= h
        set_named(m, e.weights.name, q); lm = loss_at(m, x, y)
        fd = (lp - lm) / (2 * h)
        assert abs(fd - gE[i, j]) <= 1e-5 * max(1.0, abs(fd))
    set_named(m, e.weights.name, base)


@pytest.mark.parametrize('rank', [2, 3, 4])
def test_own_reference_numpy_vs_layer(rank):
    use('numpy')
    e = Embedding(V, D, input_length = T)
    m = Sequential(init_method = 'glorot_uniform'); m.add(e)
    t = TiedDense(e)
    shape = {2: (6, D), 3: (2, 3, D), 4: (2, 3, 2, D)}[rank]
    t.build(shape)
    rng = np.random.RandomState(2)
    E = val(e.weights.value)
    X = rng.randn(*shape); G = rng.randn(*(shape[:-1] + (V,)))
    out = val(t.forward(B.asarray(X)))
    np.testing.assert_allclose(out, X @ E.T, atol = 1e-12)
    gin = val(t.backward(B.asarray(G)))
    np.testing.assert_allclose(gin, G @ E, atol = 1e-12)
    np.testing.assert_allclose(val(e.tied_gradient), G.reshape(-1, V).T @ X.reshape(-1, D), atol = 1e-12)
    assert t.output_shape == shape[:-1] + (V,)


def test_float32_dtype_preserved():
    use('numpy', floatx = 'float32')
    m, e, _ = build()
    x, y = data()
    loss, g = grads(m, x, y)
    assert g[e.weights.name].dtype == np.float32


@pytest.mark.parametrize('backend', ['numpy', 'torch'])
def test_stale_state(backend):
    use(backend)
    m, e, tied = build()
    x, y = data()
    assert e.tied_gradient is None
    m.predict(x); assert e.tied_gradient is None
    m.evaluate(x, y)
    assert e.tied_gradient is None
    out = m.forward(x, training = True)
    tied[0].backward(B.asarray(np.ones(val(out).shape)))
    assert e.tied_gradient is not None               # a backward that never reaches the Embedding
    m.forward(x, training = True)
    assert e.tied_gradient is None
    g1 = grads(m, x, y)[1][e.weights.name]
    g2 = grads(m, x, y)[1][e.weights.name]
    np.testing.assert_allclose(g1, g2, atol = 1e-12)
    assert e.tied_gradient is None
    for mode in ('manual', 'auto', 'manual'):
        B.set_differentiation(mode)
        m.train_on_batch(x, y)
        assert e.tied_gradient is None
        assert all(p.grad is None for p in m.parameters())


def test_abandoned_backward_does_not_leak_into_next_pass():
    use('numpy')
    m, e, tied = build()
    x, y = data()
    set_weights(m)
    out = m.forward(x, training = True)
    tied[0].backward(B.asarray(np.ones(val(out).shape)))   # abandoned
    got = grads(m, x, y)[1][e.weights.name]
    m2, e2, _ = build()
    for p, q in zip(m2.parameters(), m.parameters()):
        p.value = q.value
    ref = grads(m2, x, y)[1][e2.weights.name]
    np.testing.assert_allclose(got, ref, atol = 1e-12)


def test_frozen_and_unfreeze():
    use('numpy')
    m, e, tied = build()
    x, y = data()
    e.trainable = False
    loss, g = grads(m, x, y)
    assert e.weights.name not in g and e.tied_gradient is None
    e.trainable = True
    loss, g2 = grads(m, x, y)
    assert e.weights.name in g2 and np.abs(g2[e.weights.name]).max() > 0
    e.trainable = False
    out = m.forward(x, training = True)
    G = np.random.RandomState(0).randn(*val(out).shape)
    gin = val(tied[0].backward(B.asarray(G)))
    np.testing.assert_allclose(gin, G @ val(e.weights.value), atol = 1e-12)
    assert e.tied_gradient is None


def test_tape_release_leaves_no_traced():
    use('numpy', mode = 'auto')
    m, e, tied = build()
    x, y = data()
    grads(m, x, y)
    gc.collect()
    assert e.tied_gradient is None
    assert not [o for o in gc.get_objects() if isinstance(o, autodiff.Variable)]
    for l in m.layers:
        for a, v in vars(l).items():
            assert not isinstance(v, autodiff.Variable), (l.name, a)


def load_old(path, name):
    src = subprocess.run(['git', 'show', 'c42e7ff:' + path], cwd = ROOT, capture_output = True, text = True, check = True).stdout
    spec = importlib.util.spec_from_loader(name, loader = None)
    mod = importlib.util.module_from_spec(spec)
    pkg = 'ztlearn.dl.layers' if 'layers' in path else 'ztlearn.dl.models'
    src = src.replace('from .', 'from ' + pkg + '.')
    exec(compile(src, name + '.py', 'exec'), mod.__dict__)
    return mod


@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_embedding_unchanged_vs_c42e7ff(mode):
    use('numpy', mode)
    old = load_old('ztlearn/dl/layers/embedding.py', 'old_embedding')
    x, y = data()
    outs = []
    for cls in (old.Embedding, Embedding):
        m = Sequential(init_method = 'glorot_uniform')
        m.add(cls(V, D, input_length = T)); m.add(Dense(V))
        m.compile('sparse_categorical_crossentropy', 'sgd')
        set_weights(m, 4)
        outs.append((val(m.forward(x)), grads(m, x, y)))
    np.testing.assert_array_equal(outs[0][0], outs[1][0])
    for n in outs[0][1][1]:
        np.testing.assert_array_equal(outs[0][1][1][n], outs[1][1][1][n])


@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_default_gpt_matches_old(mode):
    use('numpy', mode)
    old = load_old('ztlearn/dl/models/gpt.py', 'old_gpt').GPT
    kw = dict(num_experts = 2)
    a = old(10, 8, 16, 2, 4, **kw); b = GPT(10, 8, 16, 2, 4, **kw)
    assert [(type(l).__name__, l.name) for l in a.layers] == [(type(l).__name__, l.name) for l in b.layers]
    rng = np.random.RandomState(0)
    for p, q in zip(a.parameters(), b.parameters()):
        assert p.name == q.name
        w = rng.randn(*val(p.value).shape) * 0.3
        p.value = B.asarray(w, dtype = 'float64'); q.value = B.asarray(w, dtype = 'float64')
    a.compile(); b.compile()
    x = np.random.RandomState(1).randint(0, 10, size = (2, 8)); y = np.random.RandomState(2).randint(0, 10, size = (2, 8))
    np.testing.assert_array_equal(val(a.forward(x)), val(b.forward(x)))
    ga = grads(a, x, y)[1]; gb = grads(b, x, y)[1]
    assert ga.keys() == gb.keys()
    for k in ga:
        np.testing.assert_array_equal(ga[k], gb[k])


@pytest.mark.parametrize('kw', [dict(), dict(num_experts = 3, expert_top_k = 2), dict(normalization = 'rms'),
                                dict(positional = 'sinusoidal'), dict(dropout = 0.1), dict(one_layer = True)])
@pytest.mark.parametrize('backend', ['numpy', 'torch'])
def test_tied_gpt_modes_fd(backend, kw):
    use(backend)
    kw = dict(kw)
    layers = 1 if kw.pop('one_layer', False) else 2
    m = GPT(10, 8, 16, layers, 4, tie_weights = True, **kw)
    assert isinstance(m.layers[-1], TiedDense) and m.layers[-1].source is m.layers[0]
    assert not any(p.name.endswith('dense_1/weights') for p in m.parameters())
    untied = GPT(10, 8, 16, layers, 4, **kw)
    assert len(untied.parameters()) == len(m.parameters()) + 2
    rng = np.random.RandomState(0)
    for p in m.parameters():
        p.value = B.asarray(rng.randn(*val(p.value).shape) * 0.3, dtype = 'float64')
    m.compile()
    x = np.random.RandomState(1).randint(0, 10, size = (2, 8)); y = np.random.RandomState(2).randint(0, 10, size = (2, 8))
    B.set_differentiation('manual'); B.seed(9); gm = grads(m, x, y)[1]
    B.set_differentiation('auto');   B.seed(9); ga = grads(m, x, y)[1]
    for k in gm:
        np.testing.assert_allclose(gm[k], ga[k], atol = 1e-8, rtol = 1e-7)
    if 'dropout' in kw:
        return
    B.set_differentiation('manual')
    e = m.layers[0]
    base = val(e.weights.value).copy()
    for (i, j) in [(0, 0), (3, 5), (9, 15), (int(x[0, 0]), 2)]:
        h = 1e-6
        p = base.copy(); p[i, j] += h; set_named(m, e.weights.name, p); lp = loss_at(m, x, y)
        q = base.copy(); q[i, j] -= h; set_named(m, e.weights.name, q); lm = loss_at(m, x, y)
        fd = (lp - lm) / (2 * h)
        assert abs(fd - gm[e.weights.name][i, j]) <= 1e-5 * max(1.0, abs(fd)), (i, j, fd, gm[e.weights.name][i, j])
    set_named(m, e.weights.name, base)


def test_numpy_vs_torch_tied_gpt():
    pytest.importorskip('torch')
    res = {}
    for bk in ('numpy', 'torch'):
        use(bk)
        m = GPT(10, 8, 16, 2, 4, tie_weights = True)
        rng = np.random.RandomState(0)
        for p in m.parameters():
            p.value = B.asarray(rng.randn(*val(p.value).shape) * 0.3, dtype = 'float64')
        m.compile()
        x = np.random.RandomState(1).randint(0, 10, size = (2, 8)); y = np.random.RandomState(2).randint(0, 10, size = (2, 8))
        res[bk] = grads(m, x, y)
    for k in res['numpy'][1]:
        np.testing.assert_allclose(res['numpy'][1][k], res['torch'][1][k], atol = 1e-8, rtol = 1e-7)


def test_shared_parameter_updated_once_per_step():
    use('numpy')
    m, e, _ = build()
    set_weights(m)
    x, y = data()
    lr = m.optimizer.lr if hasattr(m.optimizer, 'lr') else None
    assert lr is not None
    b = val(e.weights.value).copy()
    g = grads(m, x, y)[1][e.weights.name]
    m.train_on_batch(x, y)
    np.testing.assert_allclose(b - val(e.weights.value), lr * g, atol = 1e-12, rtol = 1e-9)
    assert sum(1 for p in m.parameters() if p.name == e.weights.name) == 1


@pytest.mark.parametrize('src,dst', [('numpy', 'torch'), ('torch', 'numpy')])
def test_save_load_across_backends(tmp_path, src, dst):
    pytest.importorskip('torch')
    f = str(tmp_path / 'w.npz')
    use(src)
    m = GPT(10, 8, 16, 1, 4, tie_weights = True); m.compile(optimizer = 'adam')
    x = np.random.RandomState(1).randint(0, 10, size = (2, 8)); y = np.random.RandomState(2).randint(0, 10, size = (2, 8))
    m.train_on_batch(x, y)
    m.save_weights(f, optimizer = True)
    assert not any('tieddense' in k for k in np.load(f).keys())
    lo = val(m.forward(x))
    use(dst)
    n = GPT(10, 8, 16, 1, 4, tie_weights = True); n.compile(optimizer = 'adam')
    n.load_weights(f, optimizer = True)
    np.testing.assert_allclose(val(n.forward(x)), lo, atol = 1e-5)
    u = GPT(10, 8, 16, 1, 4); u.compile(optimizer = 'adam')
    before = [val(p.value).copy() for p in u.parameters()]
    with pytest.raises(Exception):
        u.load_weights(f)
    for b, p in zip(before, u.parameters()):
        np.testing.assert_array_equal(b, val(p.value))


def test_summary(capsys):
    use('numpy')
    m = GPT(10, 8, 16, 1, 4, tie_weights = True)
    m.summary()
    assert 'TiedDense' in capsys.readouterr().out


@pytest.mark.parametrize('bad', [np.bool_(True), np.bool_(False), 0, 1, None, 'yes', 1.0, [True]])
def test_bad_tie_weights(bad):
    use('numpy')
    with pytest.raises(ValueError, match = 'tie_weights'):
        GPT(10, 8, 16, 1, 4, tie_weights = bad)
    assert GPT(10, 8, 16, 1, 4).layers[0].name == 'embedding_1'


def test_tieddense_error_paths():
    use('numpy')
    for bad in (None, 3, Dense(3), 'embedding_1'):
        with pytest.raises(ValueError, match = 'source'):
            TiedDense(bad)
    e = Embedding(V, D, input_length = T)
    with pytest.raises(ValueError):
        TiedDense(e).build((T, D))                  # unbuilt source
    m = Sequential(init_method = 'glorot_uniform'); m.add(e)
    with pytest.raises(ValueError) as ei:
        TiedDense(e).build((T, D + 1))
    assert str(D) in str(ei.value) and str(D + 1) in str(ei.value)
    m2 = Sequential(init_method = 'glorot_uniform')
    with pytest.raises(ValueError):
        m2.add(TiedDense(Embedding(V, D, input_length = T)))   # source not in the model / unbuilt


def test_two_models_same_process_independent():
    use('numpy')
    a = GPT(10, 8, 16, 1, 4, tie_weights = True, layer_prefix = 'a_')
    b = GPT(10, 8, 16, 1, 4, tie_weights = True, layer_prefix = 'b_')
    a.compile(); b.compile()
    x = np.random.RandomState(1).randint(0, 10, size = (2, 8)); y = np.random.RandomState(2).randint(0, 10, size = (2, 8))
    a.train_on_batch(x, y)
    assert b.layers[0].tied_gradient is None and a.layers[0].tied_gradient is None
    assert a.layers[-1].source is a.layers[0] and b.layers[-1].source is b.layers[0]


def test_generate_and_frozen_fit():
    use('numpy', floatx = 'float32')
    m = GPT(10, 8, 16, 1, 4, tie_weights = True); m.compile(optimizer = 'adam')
    out = m.generate(np.array([1, 2, 3]), 20, temperature = 0)
    assert len(out) == 23 and m.layers[0].tied_gradient is None
    out = m.generate(np.array(list(range(10)) * 3), 5, temperature = 1.0, top_k = 3)
    assert out.min() >= 0 and out.max() < 10
    m.trainable = False
    before = [val(p.value).copy() for p in m.parameters()]
    x = np.random.RandomState(1).randint(0, 10, size = (4, 8)); y = np.random.RandomState(2).randint(0, 10, size = (4, 8))
    m.fit(x, y, batch_size = 2, epochs = 1)
    for b, p in zip(before, m.parameters()):
        np.testing.assert_array_equal(b, val(p.value))


def test_example_flag_misuse_and_help():
    d = os.path.join(ROOT, 'examples', 'text', 'shakespeare')
    env = dict(os.environ, MPLBACKEND = 'Agg')
    r = subprocess.run([PY, 'shakespeare_gpt.py', '--tie-weights', '1'], cwd = d, capture_output = True, text = True, env = env)
    assert r.returncode == 2
    r = subprocess.run([PY, 'shakespeare_gpt.py', '--help'], cwd = d, capture_output = True, text = True, env = env)
    assert '--tie-weights' in r.stdout


def test_docs_mention():
    txt = ''
    for r, _, fs in os.walk(os.path.join(ROOT, 'docs', 'source')):
        for f in fs:
            if f.endswith('.rst'):
                txt += open(os.path.join(r, f)).read()
    assert 'TiedDense' in txt and 'tie_weights' in txt and '--tie-weights' in txt
