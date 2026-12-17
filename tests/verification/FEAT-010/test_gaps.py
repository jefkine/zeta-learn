"""Verifier gap tests for FEAT-010 (GPT with mixture-of-experts blocks)."""
import importlib.util
import os
import re
import subprocess

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.dl.layers import MixtureOfExperts, TransformerBlock, FeedForward
from ztlearn.dl.models import GPT, Sequential

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
EXAMPLE_DIR = os.path.join(ROOT, 'examples', 'text', 'shakespeare')
PY = os.path.join(ROOT, '.venv', 'bin', 'python')


@pytest.fixture(autouse = True)
def restore():
    yield
    B.set_backend('numpy'); B.set_floatx('float32'); B.set_differentiation('manual')


def use(name, mode = 'manual', floatx = 'float64'):
    if name == 'torch':
        pytest.importorskip('torch')
    B.set_backend(name); B.set_floatx(floatx); B.set_differentiation(mode); B.seed(3)


def val(x):
    return np.asarray(B.to_numpy(x))


def small(**kw):
    return GPT(10, 8, 16, 2, 4, **kw)


def blocks(m):
    return [l for l in m.layers if isinstance(l, TransformerBlock)]


# ---- argument validation ------------------------------------------------------------------------
@pytest.mark.parametrize('bad', [True, False, 0, -1, 1.0, 2.5, '3', [3], np.float64(2)])
def test_bad_num_experts(bad):
    with pytest.raises(ValueError, match = 'num_experts'):
        small(num_experts = bad)


@pytest.mark.parametrize('bad', [True, False, 0, -1, 1.0, '2', np.float32(1)])
def test_bad_expert_top_k(bad):
    with pytest.raises(ValueError, match = 'expert_top_k'):
        small(num_experts = 4, expert_top_k = bad)


@pytest.mark.parametrize('k', [1, 2, np.int64(2), np.int32(1)])
def test_expert_top_k_without_experts(k):
    with pytest.raises(ValueError, match = 'expert_top_k'):
        small(expert_top_k = k)


def test_top_k_above_experts_and_equal():
    with pytest.raises(ValueError, match = 'expert_top_k'):
        small(num_experts = 3, expert_top_k = 4)
    m = small(num_experts = 3, expert_top_k = 3)
    assert blocks(m)[0].feed_forward.top_k == 3


def test_numpy_ints_accepted_and_stored_as_int():
    m = small(num_experts = np.int64(3), expert_top_k = np.int32(2))
    assert m.num_experts == 3 and type(m.num_experts) is int
    assert m.expert_top_k == 2 and type(m.expert_top_k) is int


def test_bad_before_any_layer_added_and_same_message_for_any_depth(monkeypatch):
    calls = []
    orig = Sequential.add
    monkeypatch.setattr(Sequential, 'add', lambda self, *a, **k: (calls.append(1), orig(self, *a, **k))[1])
    msgs = set()
    for n in (1, 2, 5):
        with pytest.raises(ValueError) as e:
            GPT(10, 8, 16, n, 4, num_experts = 0)
        msgs.add(str(e.value))
    assert len(msgs) == 1
    with pytest.raises(ValueError):
        GPT(10, 8, 16, 2, 4, expert_top_k = 2)
    with pytest.raises(ValueError):
        GPT(10, 8, 16, 2, 4, num_experts = 2, expert_top_k = 3)
    assert calls == []


def test_prefix_not_consumed_by_failed_construction():
    with pytest.raises(ValueError):
        GPT(10, 8, 16, 2, 4, num_experts = 0, layer_prefix = 'a_')
    m = GPT(10, 8, 16, 2, 4, num_experts = 2, layer_prefix = 'a_')
    assert all(l.name.startswith('a_') for l in m.layers)


# ---- structure ------------------------------------------------------------------------------------
def test_structure_distinct_instances_units_activation():
    m = small(units = 8, activation = 'relu', num_experts = 3, expert_top_k = 2)
    ffs = [b.feed_forward for b in blocks(m)]
    assert len(ffs) == 2 and ffs[0] is not ffs[1]
    assert all(isinstance(f, MixtureOfExperts) and f.top_k == 2 for f in ffs)
    for f in ffs:
        exps = [s for s in f.sublayers() if s.name.split('/')[-1].startswith('expert_')]
        assert len(exps) == 3
        for e in exps:
            assert isinstance(e, FeedForward)
            assert e.units == 8 and e.activation == 'relu'
    names = [p.name for p in m.parameters()]
    assert len(names) == len(set(names))
    assert any(n.endswith('feed_forward/gate/weights') for n in names)
    assert any(n.endswith('feed_forward/expert_2/hidden/weights') for n in names)
    m.summary()
    assert [type(l) for l in m.layers] == [type(l) for l in small().layers]


def test_default_unchanged_vs_base_commit():
    src = subprocess.run(['git', 'show', 'f30bf15:ztlearn/dl/models/gpt.py'], cwd = ROOT, capture_output = True, text = True, check = True).stdout
    spec = importlib.util.spec_from_loader('gpt_base', loader = None)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(src.replace('from .', 'from ztlearn.dl.models.'),'gpt_base.py', 'exec'), mod.__dict__)
    B.set_floatx('float64')
    for kw in ({}, {'normalization': 'rms', 'positional': 'sinusoidal', 'units': 12, 'activation': 'relu'}):
        old = mod.GPT(10, 8, 16, 2, 4, **kw)
        for a in ({}, {'num_experts': None, 'expert_top_k': None}):
            new = small(**kw, **a)
            assert [(p.name, p.value.shape) for p in old.parameters()] == [(p.name, p.value.shape) for p in new.parameters()]
            assert [type(l).__name__ for l in old.layers] == [type(l).__name__ for l in new.layers]
            rs = np.random.RandomState(0)
            for po, pn in zip(old.parameters(), new.parameters()):
                v = rs.randn(*po.value.shape)
                po.value = B.asarray(v, 'float64'); pn.value = B.asarray(v, 'float64')
            x = rs.randint(0, 10, (3, 8))
            assert np.array_equal(val(old.forward(B.asarray(x))), val(new.forward(B.asarray(x))))
            assert new.num_experts is None and new.expert_top_k is None


# ---- behaviour: backends and modes ---------------------------------------------------------------------
def grads(backend, mode):
    use(backend, mode)
    m = small(units = 8, num_experts = 3, expert_top_k = 2)
    rs = np.random.RandomState(1)
    for p in m.parameters():
        p.value = B.asarray(rs.randn(*p.value.shape) * 0.3, 'float64')
    m.compile(loss = 'sparse_categorical_crossentropy', optimizer = 'adam')
    x = rs.randint(0, 10, (4, 8)); y = rs.randint(0, 10, (4, 8))
    from ztlearn import differentiation
    eng = differentiation.get_engine()
    loss, _ = eng.gradients(m, m.objective, B.asarray(x), B.asarray(y, 'int64'))
    out = {p.name: val(p.grad).copy() for p in m.parameters()}
    eng.release(m)
    return float(loss), out


@pytest.mark.parametrize('pair', [(('numpy', 'manual'), ('numpy', 'auto')), (('numpy', 'manual'), ('torch', 'auto')),
                                  (('numpy', 'manual'), ('torch', 'manual'))])
def test_grad_agreement(pair):
    (b1, m1), (b2, m2) = pair
    l1, g1 = grads(b1, m1)
    l2, g2 = grads(b2, m2)
    assert abs(l1 - l2) < 1e-8
    assert g1.keys() == g2.keys()
    for k in g1:
        assert np.allclose(g1[k], g2[k], atol = 1e-8, rtol = 1e-6), k
    assert any(np.abs(g).max() > 0 for k, g in g1.items() if 'feed_forward/gate' in k)


@pytest.mark.parametrize('backend', ['numpy', 'torch'])
def test_generate_save_load_and_freeze(backend, tmp_path):
    use(backend, 'manual', 'float32')
    m = small(num_experts = 3, expert_top_k = 2)
    m.compile(optimizer = 'adam')
    out = m.generate([1, 2, 3], 5, temperature = 0)
    assert out.shape == (8,) and out.dtype == np.int64
    out = m.generate(list(range(10)) * 2, 6, temperature = 1.0, top_k = 3)
    assert out.shape == (26,) and out.min() >= 0 and out.max() < 10
    f = str(tmp_path / 'w.npz')
    m.save_weights(f, optimizer = True)
    m2 = small(num_experts = 3, expert_top_k = 2)
    m2.compile(optimizer = 'adam')
    m2.load_weights(f)
    assert np.array_equal(m.generate([1, 2, 3], 5, temperature = 0), m2.generate([1, 2, 3], 5, temperature = 0))
    plain = small()
    plain.compile(optimizer = 'adam')
    with pytest.raises(ValueError):
        plain.load_weights(f)
    f2 = str(tmp_path / 'p.npz')
    plain.save_weights(f2)
    before = [val(p.value).copy() for p in m2.parameters()]
    with pytest.raises(ValueError):
        m2.load_weights(f2)
    assert all(np.array_equal(a, val(p.value)) for a, p in zip(before, m2.parameters()))
    m2.trainable = False
    assert all(not p.trainable for p in m2.parameters())


# ---- the example ---------------------------------------------------------------------------------------------
def strip(s):
    return re.sub(r'\d\d:\d\d:\d\d', 'T', s)


def run(*args, backend = 'numpy', diff = 'manual'):
    env = dict(os.environ, MPLBACKEND = 'Agg', ZTLEARN_BACKEND = backend, ZTLEARN_DIFF = diff, OMP_NUM_THREADS = '2')
    return subprocess.run([PY, 'shakespeare_gpt.py', '--chars', '3000', '--length', '16', '--step', '8', '--embedding', '16',
                           '--layers', '1', '--heads', '2', '--epochs', '1', '--generate', '20', *args],
                          cwd = EXAMPLE_DIR, env = env, capture_output = True, text = True, timeout = 300)


@pytest.mark.parametrize('args', [['--experts', '-1'], ['--expert-top-k', '-2'], ['--experts', '3', '--expert-top-k', '4'],
                                  ['--expert-top-k', '2'], ['--experts', '0', '--expert-top-k', '1'],
                                  ['--experts', '-1', '--expert-top-k', '-1']])
def test_example_errors(args):
    r = run(*args)
    assert r.returncode != 0
    assert 'Traceback' not in r.stderr
    lines = [l for l in r.stderr.splitlines() if l.strip()]
    assert len(lines) == 1, r.stderr
    assert 'expert' in lines[0]
    assert 'epoch' not in r.stdout


@pytest.mark.parametrize('backend,diff', [('numpy', 'manual'), ('torch', 'auto')])
def test_example_runs_with_experts(backend, diff):
    if backend == 'torch':
        pytest.importorskip('torch')
    r = run('--experts', '3', '--expert-top-k', '2', backend = backend, diff = diff)
    assert r.returncode == 0, r.stderr
    assert 'parameters=' in r.stdout
    plain = run(backend = backend, diff = diff)
    assert plain.returncode == 0, plain.stderr
    zero = run('--experts', '0', '--expert-top-k', '0', backend = backend, diff = diff)
    assert strip(plain.stdout) == strip(zero.stdout)

    def count(s):
        return int(re.search(r'parameters=(\d+)', s).group(1))

    assert count(r.stdout) > count(plain.stdout)
    vocab = int(re.search(r'vocab[a-z_ ]*[=:] ?(\d+)', r.stdout).group(1)) if re.search(r'vocab[a-z_ ]*[=:] ?(\d+)', r.stdout) else None
    if vocab:
        use('numpy', 'manual', 'float32')
        m = GPT(vocab, 16, 16, 1, 2, num_experts = 3, expert_top_k = 2)
        assert sum(int(np.prod(p.value.shape)) for p in m.parameters()) == count(r.stdout)
        m = GPT(vocab, 16, 16, 1, 2)
        assert sum(int(np.prod(p.value.shape)) for p in m.parameters()) == count(plain.stdout)


def test_docs_name_the_arguments():
    txt = ''
    for dp, _, fs in os.walk(os.path.join(ROOT, 'docs', 'source')):
        for f in fs:
            if f.endswith('.rst'):
                txt += open(os.path.join(dp, f)).read()
    for w in ('num_experts', 'expert_top_k', '--experts', '--expert-top-k'):
        assert w in txt
