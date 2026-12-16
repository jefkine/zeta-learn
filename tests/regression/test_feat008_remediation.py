# -*- coding: utf-8 -*-
"""Regressions for the FEAT-008 example options and perplexity of huge integers (backend neutral)."""
import math
import os
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
EXDIR = os.path.join(ROOT, 'examples', 'text', 'shakespeare')

SMALL = ['--chars', '4000', '--length', '16', '--embedding', '16', '--layers', '1', '--heads', '2', '--epochs', '1']


def run_example(*opts):
    env = dict(os.environ, MPLBACKEND = 'Agg', OMP_NUM_THREADS = '2')
    return subprocess.run([sys.executable, 'shakespeare_gpt.py'] + SMALL + list(opts),
                          cwd = EXDIR, capture_output = True, text = True, env = env, timeout = 300)


def test_perplexity_huge_positive_integer_is_inf():
    from ztlearn.utils import perplexity
    assert perplexity(10 ** 400) == math.inf


def test_perplexity_huge_negative_integer_is_zero():
    from ztlearn.utils import perplexity
    assert perplexity(-10 ** 400) == 0.0
    assert perplexity([10 ** 400, -10 ** 400, 0]) == [math.inf, 0.0, 1.0]


@pytest.mark.parametrize('opts', [
    ['--temperature', '-1'],
    ['--temperature', 'nan'],
    ['--temperature', 'inf'],
    ['--batch-size', '0'],
    ['--batch-size', '-4'],
    ['--generate', '-1'],
])
def test_bad_option_ends_before_training(opts):
    result = run_example(*opts)
    lines  = [line for line in result.stderr.splitlines() if line.strip()]

    assert result.returncode != 0
    assert len(lines) == 1, result.stderr
    assert 'Traceback' not in result.stderr
    assert 'shakespeare gpt:' not in result.stdout
    assert 'epoch' not in result.stdout
