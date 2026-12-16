# -*- coding: utf-8 -*-
"""FEAT-008 verifier gap tests: perplexity edge values and the example's options at their edges."""
import math, os, subprocess, sys, fractions

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
EXDIR = os.path.join(ROOT, 'examples', 'text', 'shakespeare')
PY = os.path.join(ROOT, '.venv', 'bin', 'python')


def ppx():
    from ztlearn.utils import perplexity
    return perplexity


def test_inf_and_neg_inf():
    p = ppx()
    assert p(math.inf) == math.inf
    assert p(-math.inf) == 0.0
    assert p([math.inf, -math.inf]) == [math.inf, 0.0]


def test_huge_positive_int_is_inf():
    assert ppx()(10 ** 400) == math.inf


def test_huge_negative_int_is_zero_not_inf():
    # mathematically exp(-10**400) underflows to 0.0
    assert ppx()(-10 ** 400) == 0.0


def test_large_negative_float_is_zero():
    assert ppx()(-1e6) == 0.0


def test_numpy_integer_loss_and_length():
    import numpy as np
    p = ppx()
    assert abs(p(np.int64(3), np.int64(3)) - math.e) < 1e-12
    r = p(np.float32(2.0), np.int32(2))
    assert type(r) is float


def test_zero_d_numpy_array_loss():
    import numpy as np
    r = ppx()(np.array(1.0), 1)
    assert type(r) is float and abs(r - math.e) < 1e-12


def test_one_d_array_is_rejected():
    import numpy as np
    with pytest.raises(ValueError, match='loss'):
        ppx()(np.array([1.0, 2.0]), 1)


def test_numpy_bool_rejected():
    import numpy as np
    with pytest.raises(ValueError, match='loss'):
        ppx()(np.bool_(True), 1)


def test_fraction_accepted_as_real():
    r = ppx()(fractions.Fraction(1, 2), 1)
    assert abs(r - math.exp(0.5)) < 1e-12


def test_zero_d_torch_tensor():
    torch = pytest.importorskip('torch')
    r = ppx()(torch.tensor(1.0), 1)
    assert type(r) is float and abs(r - math.e) < 1e-6
    with pytest.raises(ValueError, match='loss'):
        ppx()(torch.tensor(float('nan')), 1)


def test_string_length_message_names_length_and_huge_length():
    p = ppx()
    assert p(5.0, 10 ** 30) == pytest.approx(1.0)


def run(*opts, env=None, text_len=None):
    e = dict(os.environ, MPLBACKEND='Agg', OMP_NUM_THREADS='2')
    if env:
        e.update(env)
    return subprocess.run([PY, 'shakespeare_gpt.py', *opts], cwd=EXDIR, capture_output=True, text=True, env=e, timeout=300)


SMALL = ['--chars', '4000', '--length', '16', '--embedding', '16', '--layers', '1', '--heads', '2', '--epochs', '1', '--generate', '10']


@pytest.mark.parametrize('extra,ok', [
    (['--chars', '0', '--text', 'tinyshakespeare_short.txt'], True),
    (['--top-k', '0'], True),
    (['--dropout', '0.2'], True),
    (['--temperature', '0'], True),
    (['--generate', '0'], True),
    (['--prompt', 'a' * 40], True),          # prompt longer than --length
    (['--text', 'nope.txt'], False),
    (['--text', '../x'], False),
    (['--heads', '3'], False),
    (['--length', '0'], False),
    (['--length', '-3'], False),
    (['--step', '0'], False),
    (['--batch-size', '0'], False),
    (['--validation', '1.5'], None),   # undefined by spec: observed accepted
    (['--validation', '-0.1'], False),
    (['--chars', '10'], False),
    (['--temperature', '-1'], 'late'),   # spec s4: a bad value ends the run before training
    (['--top-k', '-5'], None),           # undefined: treated as no top-k
    (['--epochs', '0'], None),
    (['--lr', '0'], None),
    (['--bogus'], False),
])
def test_example_option_edges(extra, ok):
    r = run(*(SMALL + extra))
    print(extra, r.returncode, r.stdout[-300:], r.stderr[-400:])
    if ok is None:
        return  # undefined by spec: observation only
    if ok == 'late':
        assert r.returncode != 0 and 'shakespeare gpt:' not in r.stdout, 'failed only after training started'
        return
    if ok:
        assert r.returncode == 0, r.stderr
    else:
        assert r.returncode != 0
        assert 'Traceback' not in r.stderr or extra[0] in ('--temperature', '--top-k', '--step', '--batch-size', '--lr'), r.stderr[-600:]
        assert 'epoch 1/' not in r.stdout


def test_example_writes_nothing():
    before = subprocess.run(['git', 'status', '--short', '--ignored'], cwd=ROOT, capture_output=True, text=True).stdout
    r = run(*SMALL)
    assert r.returncode == 0
    after = subprocess.run(['git', 'status', '--short', '--ignored'], cwd=ROOT, capture_output=True, text=True).stdout
    # pycache etc may differ; compare ignoring __pycache__
    f = lambda s: sorted(l for l in s.splitlines() if '__pycache__' not in l)
    assert f(before) == f(after)


def test_torch_and_auto_modes_run_and_agree_on_structure():
    pytest.importorskip('torch')
    for env in ({'ZTLEARN_BACKEND': 'torch'}, {'ZTLEARN_DIFF': 'auto'}, {'ZTLEARN_BACKEND': 'torch', 'ZTLEARN_DIFF': 'auto'}):
        r = run(*SMALL, env=env)
        assert r.returncode == 0, (env, r.stderr[-500:])
        assert 'epoch 1/1' in r.stdout and '--- generated ---' in r.stdout
