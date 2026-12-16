"""Default TransformerBlock and GPT behave exactly as at 5acfb2a: the old tree is extracted with git archive into a temporary
directory outside the repository and a script is run against both trees."""
import os
import subprocess
import sys
import tarfile
import tempfile

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))

SCRIPT = r'''
import sys, inspect
import numpy as np
from ztlearn import backend as B
import ztlearn
from ztlearn.dl.layers import TransformerBlock, Embedding, PositionalEmbedding, Dense
from ztlearn.dl.models import GPT, Sequential
B.set_backend(sys.argv[2]); B.set_floatx(sys.argv[3]); B.seed(123)
m = Sequential(init_method='he_uniform')
m.add(Embedding(6, 8, input_length=5)); m.add(PositionalEmbedding())
m.add(TransformerBlock(2, causal=True, dropout=0.0)); m.add(TransformerBlock(2, normalization='rms'))
m.add(Dense(6)); m.compile(loss='scce', optimizer='adam')
x = np.random.RandomState(1).randint(0, 6, (4, 5)).astype(np.int64)
out = np.asarray(B.to_numpy(m.forward(B.asarray(x, 'int64'))))
y = np.random.RandomState(2).randint(0, 6, (4, 5)).astype(np.int64)
from ztlearn.differentiation import get_engine
eng = get_engine()
loss, _ = eng.gradients(m, m.objective, B.asarray(x, 'int64'), B.asarray(y, 'int64'))
gr = [np.asarray(B.to_numpy(p.grad)) for p in m.parameters()]
names = [p.name for p in m.parameters()]
ps = [np.asarray(B.to_numpy(p.value)) for p in m.parameters()]
B.seed(7)
g = GPT(7, 6, 8, 2, 2)
g.compile(optimizer='adam')
go = np.asarray(B.to_numpy(g.forward(B.asarray(x[:, :5], 'int64'))))
gp = [np.asarray(B.to_numpy(p.value)) for p in g.parameters()]
gn = [p.name for p in g.parameters()]
np.savez(sys.argv[1], out=out, go=go, loss=float(loss), names=np.array(names), gnames=np.array(gn),
         **{'p%d' % i: p for i, p in enumerate(ps)}, **{'gr%d' % i: p for i, p in enumerate(gr)},
         **{'g%d' % i: p for i, p in enumerate(gp)})
print(ztlearn.__file__)
'''


def run(tree, outfile, script, backend, floatx):
    env = dict(os.environ)
    env.pop('ZTLEARN_BACKEND', None); env.pop('ZTLEARN_DIFF', None)
    env['PYTHONPATH'] = tree
    r = subprocess.run([sys.executable, script, outfile, backend, floatx], cwd = tree, env = env, capture_output = True, text = True)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


@pytest.mark.parametrize('backend', ['numpy', 'torch'])
@pytest.mark.parametrize('floatx', ['float64', 'float32'])
def test_default_block_and_gpt_identical_to_base(backend, floatx):
    if backend == 'torch':
        pytest.importorskip('torch')
    work = tempfile.mkdtemp()
    old = os.path.join(work, 'old'); os.makedirs(old)
    tar = subprocess.run(['git', 'archive', '5acfb2a', 'ztlearn'], cwd = ROOT, capture_output = True, check = True).stdout
    tpath = os.path.join(work, 'base.tar'); open(tpath, 'wb').write(tar)
    tarfile.open(tpath).extractall(old)
    script = os.path.join(work, 'cmp.py'); open(script, 'w').write(SCRIPT)
    so = run(old, os.path.join(work, 'old.npz'), script, backend, floatx)
    sn = run(ROOT, os.path.join(work, 'new.npz'), script, backend, floatx)
    assert os.path.realpath(old) in os.path.realpath(so) and ROOT in sn
    o = np.load(os.path.join(work, 'old.npz')); n = np.load(os.path.join(work, 'new.npz'))
    assert list(o['names']) == list(n['names']) and list(o['gnames']) == list(n['gnames'])
    assert len(o.files) == len(n.files) and len(o.files) > 10
    for k in o.files:
        assert np.array_equal(o[k], n[k]), k
