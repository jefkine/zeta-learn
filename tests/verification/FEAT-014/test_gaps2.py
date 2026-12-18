"""Second batch of verifier gap tests for FEAT-014: GPT unchanged vs 6b848b0, torch autograd on DecoderBlock, Sequential refusal state."""
import os, subprocess, tempfile, zlib
import numpy as np
import pytest
from ztlearn import backend as B
from ztlearn.dl.layers import DecoderBlock, CrossAttention, Dense
from ztlearn.dl.models import Sequential

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
PY = os.path.join(ROOT, '.venv', 'bin', 'python')


@pytest.fixture(autouse = True)
def restore():
    yield
    B.set_backend('numpy'); B.set_floatx('float32'); B.set_differentiation('manual')


SCRIPT = '''
import numpy as np, sys, zlib
from ztlearn import backend as B
B.set_floatx('float64'); B.seed(3)
from ztlearn.dl.models import GPT
m = GPT(11, 8, 6, 2, 2)
for p in m.parameters():
    rng = np.random.RandomState(zlib.crc32(p.name.encode()) % 2**32)
    p.value[...] = rng.uniform(-.4, .4, p.value.shape) + (1 if p.name.endswith('gamma') else 0)
x = np.random.RandomState(1).randint(0, 11, (2, 6))
y = m.forward(x, True)
g = m.backward(np.ones_like(y))
np.savez(sys.argv[1], y, *[p.grad for p in m.parameters()])
'''


def test_gpt_and_backend_all_identical_to_6b848b0():
    with tempfile.TemporaryDirectory(prefix = 'f14old') as d:
        r = subprocess.run('git -C {} archive 6b848b0 ztlearn | tar -x -C {}'.format(ROOT, d), shell = True, capture_output = True, text = True)
        assert r.returncode == 0, r.stderr
        sc = os.path.join(d, 'run.py')
        with open(sc, 'w') as f:
            f.write(SCRIPT)
        res = {}
        for tag, cwd in (('old', d), ('new', ROOT)):
            env = dict(os.environ, PYTHONPATH = cwd)
            env.pop('ZTLEARN_BACKEND', None)
            o = os.path.join(d, tag + '.npz')
            p = subprocess.run([PY, sc, o], cwd = cwd, env = env, capture_output = True, text = True)
            assert p.returncode == 0, p.stderr
            res[tag] = np.load(o)
        assert len(res['old'].files) > 10
        for k in res['old'].files:
            assert np.array_equal(res['old'][k], res['new'][k]), k


def test_torch_autograd_decoder_block_matches_numpy_manual():
    torch = pytest.importorskip('torch')
    N, T, D, S, C = 2, 4, 6, 5, 3
    rs = np.random.RandomState
    x, c, r = rs(1).randn(N, T, D), rs(2).randn(N, S, C), rs(3).randn(N, T, D)
    B.set_backend('numpy'); B.set_floatx('float64')
    L = DecoderBlock(3, normalization = 'rms'); L.name = 'db'; L.build([(T, D), (S, C)])
    W = {}
    for p in L.parameters():
        a = rs(zlib.crc32(p.name.encode()) % 2**32).uniform(-.4, .4, p.value.shape) + (1 if p.name.endswith('gamma') else 0)
        p.value[...] = a
        W[p.name] = a
    L.forward([x, c], True)
    gx, gc = L.backward(r)
    ref = {p.name: np.array(p.grad) for p in L.parameters()}
    B.set_backend('torch'); B.set_floatx('float64')
    T2 = DecoderBlock(3, normalization = 'rms'); T2.name = 'db'; T2.build([(T, D), (S, C)])
    ps = T2.parameters()
    for p in ps:
        p.value = torch.tensor(W[p.name], requires_grad = True)
    xt, ct = torch.tensor(x, requires_grad = True), torch.tensor(c, requires_grad = True)
    y = T2.forward([xt, ct], True)
    gs = torch.autograd.grad((y * torch.tensor(r)).sum(), [xt, ct] + [p.value for p in ps])
    assert np.abs(gs[0].numpy() - gx).max() < 1e-9 and np.abs(gs[1].numpy() - gc).max() < 1e-9
    for p, g in zip(ps, gs[2:]):
        assert np.abs(g.numpy() - ref[p.name]).max() < 1e-9, p.name


def test_sequential_refusal_leaves_model_usable():
    B.set_backend('numpy')
    for cls in (CrossAttention, DecoderBlock):
        m = Sequential()
        m.add(Dense(8, input_shape = (5, 8)))
        n = len(m.layers)
        with pytest.raises(ValueError):
            m.add(cls(2))
        m.add(Dense(4))
        assert m.layers[-1].output_shape == (5, 4) and len(m.layers) == n + 1
