# -*- coding: utf-8 -*-
"""FEAT-008 cycle 2 verifier tests: neighbours of F-01..F-03 and valid values the fix must not reject."""
import math, os, subprocess, fractions

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
EXDIR = os.path.join(ROOT, 'examples', 'text', 'shakespeare')
PY = os.path.join(ROOT, '.venv', 'bin', 'python')
SMALL = ['--chars', '4000', '--length', '16', '--embedding', '16', '--layers', '1', '--heads', '2', '--epochs', '1', '--generate', '20']


def run(*opts):
    env = dict(os.environ, MPLBACKEND = 'Agg', OMP_NUM_THREADS = '2')
    return subprocess.run([PY, 'shakespeare_gpt.py'] + SMALL + list(opts),
                          cwd = EXDIR, capture_output = True, text = True, env = env, timeout = 300)


def ppx():
    from ztlearn.utils import perplexity
    return perplexity


@pytest.mark.parametrize('opts', [['--temperature', '0'], ['--temperature', '-0.0'], ['--temperature', '1e-9'],
                                  ['--temperature', '5'], ['--batch-size', '1'], ['--batch-size', '7'],
                                  ['--top-k', '0'], ['--top-k', '1000']])
def test_valid_values_still_accepted(opts):
    r = run(*opts)
    assert r.returncode == 0, r.stderr
    assert r.stderr.strip() == ''
    assert 'epoch 1/1' in r.stdout and '--- end ---' in r.stdout


def test_generate_zero_with_good_temperature_has_no_block():
    r = run('--generate', '0', '--temperature', '0')
    assert r.returncode == 0 and '--- generated ---' not in r.stdout


@pytest.mark.parametrize('opts', [['--temperature', '-1e-9'], ['--temperature', '-inf'], ['--batch-size', '-1'],
                                  ['--generate', '-5'], ['--temperature', 'NaN'], ['--temperature', 'Infinity']])
def test_more_bad_values_rejected_before_training(opts):
    r = run(*opts)
    lines = [l for l in r.stderr.splitlines() if l.strip()]
    assert r.returncode != 0 and lines and 'Traceback' not in r.stderr
    assert 'epoch' not in r.stdout and 'shakespeare gpt:' not in r.stdout


def test_missing_file_still_one_line():
    r = run('--text', 'nope.txt')
    assert r.returncode != 0 and len([l for l in r.stderr.splitlines() if l.strip()]) == 1 and 'epoch' not in r.stdout


def test_huge_ints():
    p = ppx()
    assert p(10 ** 400) == math.inf
    assert p(-10 ** 400) == 0.0
    assert list(p((10 ** 400, -10 ** 400, 0, 5))) == [math.inf, 0.0, 1.0, math.exp(5)]
    assert p(10 ** 400, 10 ** 400) == pytest.approx(math.e)
    assert p(-10 ** 400, 10 ** 400) == pytest.approx(1 / math.e)
    assert p(10 ** 400, 10 ** 380) == math.inf
    assert p(-10 ** 400, 10 ** 380) == 0.0
    assert p(fractions.Fraction(10 ** 400)) == math.inf
    assert p(fractions.Fraction(-10 ** 400)) == 0.0
    assert p(10 ** 400, 5) == math.inf and p(-10 ** 400, 5) == 0.0
    assert p([10 ** 400, 10 ** 400]) == [math.inf, math.inf]


def test_boundary_around_overflow():
    p = ppx()
    assert math.isfinite(p(709.0)) and p(710.0) == math.inf
    assert p(-745.0) > 0.0 and p(-746.0) == 0.0
    assert p(1e308, 1) == math.inf and p(-1e308, 1) == 0.0


def test_still_rejected():
    p = ppx()
    for bad in (True, None, 'a', [[1.0]], [1.0, [2.0]], [True], float('nan'), [0.0, float('nan')]):
        with pytest.raises(ValueError):
            p(bad)
    for bad in (0, -1, True, 1.5, None, '2'):
        with pytest.raises(ValueError):
            p(1.0, bad)
    assert p([]) == []
