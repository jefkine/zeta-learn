"""Gap tests: tokens and generator state of the working tree equal those of a checkout of 6b19be5 (BASE_TREE env var)."""
import json, os, subprocess, sys
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
BASE = os.environ.get('BASE_TREE', '/tmp/claude-1000/s/584060098519/scratchpad/base')
PY = os.path.join(ROOT, '.venv', 'bin', 'python')


def run(tree, backend, diff, floatx):
    env = dict(os.environ, PYTHONPATH=tree, OMP_NUM_THREADS='2', MPLBACKEND='Agg')
    r = subprocess.run([PY, os.path.join(HERE, 'scen.py'), backend, diff, floatx], env=env, cwd=tree,
                       capture_output=True, text=True, timeout=1500)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def where(tree):
    r = subprocess.run([PY, '-c', 'import ztlearn;print(ztlearn.__file__)'], env=dict(os.environ, PYTHONPATH=tree),
                       cwd=tree, capture_output=True, text=True)
    return r.stdout.strip()


def test_trees_distinct():
    assert where(BASE).startswith(BASE)
    assert where(ROOT).startswith(ROOT)


@pytest.mark.parametrize('backend,diff,floatx', [('numpy', 'manual', 'float64'), ('numpy', 'manual', 'float32'),
                                                 ('numpy', 'auto', 'float64'), ('torch', 'manual', 'float64'),
                                                 ('torch', 'auto', 'float32')])
def test_identical(backend, diff, floatx):
    if backend == 'torch':
        pytest.importorskip('torch')
    a = run(BASE, backend, diff, floatx)
    b = run(ROOT, backend, diff, floatx)
    assert len(a) == len(b) and len(a) > 400
    bad = [k for k in a if a[k] != b[k]]
    assert not bad, bad[:5]
    # make sure the scenarios are not all trivial: sampled outputs vary across keys
    assert len({json.dumps(v) for k, v in a.items() if k.startswith('sample|')}) > 1
    assert len({json.dumps(v[0]) for k, v in a.items() if k.startswith('l|') and isinstance(v, list)}) > 10
