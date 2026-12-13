# -*- coding: utf-8 -*-
"""REFAC-010 AC-15 and AC-16: earlier suites and the sequence examples, run as subprocesses. All of them are marked slow
(the REFAC-009 chain takes about 20 minutes)."""

import os
import re
import sys

import pytest

import r10common as common

pytestmark = pytest.mark.slow

CONFIGS = {
    'numpy'      : {},
    'numpy-auto' : {'ZTLEARN_DIFF': 'auto'},
    'torch'      : {'ZTLEARN_BACKEND': 'torch'},
    'torch-auto' : {'ZTLEARN_BACKEND': 'torch', 'ZTLEARN_DIFF': 'auto'},
}

RESULT_RE = re.compile(r'^(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\s+(\S+::.+?)(?:\s+-\s.*)?$')
DROP = ('ZTLEARN_BACKEND', 'ZTLEARN_DIFF', 'PYTHONHASHSEED')


def pytest_run(targets, extra_env = None):
    cmd = [sys.executable, '-m', 'pytest'] + list(targets) + ['-q', '-p', 'no:cacheprovider', '-rA']
    return common.run(cmd, extra_env = extra_env, timeout = 5400)


def results(stdout):
    out = {}
    for line in stdout.splitlines():
        m = RESULT_RE.match(line.strip())
        if m:
            out[m.group(2)] = m.group(1)
    return out


def assert_all_passed(proc):
    tail = proc.stdout[-3000:] + proc.stderr[-1000:]
    assert proc.returncode == 0, tail
    res = results(proc.stdout)
    assert res and set(res.values()) == {'PASSED'}, (set(res.values()), tail)
    last = proc.stdout.strip().splitlines()[-1]
    assert 'passed' in last, tail
    for word in ('failed', 'error', 'skipped', 'xfailed', 'xpassed', 'deselected'):
        assert word not in last, last
    assert int(re.search(r'(\d+) passed', last).group(1)) == len(res), last


@pytest.mark.parametrize('config', list(CONFIGS))
def test_ac15_unit_and_regression_suites_pass(config):
    """AC-15: tests/unit and tests/regression pass in numpy / torch x manual / auto, every result PASSED."""
    assert_all_passed(pytest_run(['tests/unit', 'tests/regression'], CONFIGS[config]))


def test_ac15_integration_and_conv_pool_pass():
    """AC-15: tests/integration and tests/test_conv_pool.py pass (default configuration, every result PASSED)."""
    assert_all_passed(pytest_run(['tests/integration', 'tests/test_conv_pool.py']))


def test_ac16_refac009_passes():
    """AC-16: tests/acceptance/REFAC-009 passes in the default configuration (it runs REFAC-008, which runs REFAC-004 to
    REFAC-007, with the one change of section 7)."""
    proc = pytest_run(['tests/acceptance/REFAC-009'])
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-1000:]
    last = proc.stdout.strip().splitlines()[-1]
    assert 'passed' in last and 'failed' not in last and 'error' not in last, last


@pytest.mark.parametrize('script', ['seq_rnn.py', 'seq_gru.py', 'seq_lstm.py'])
def test_ac16_sequence_examples_exit_zero(script):
    """AC-16: the three scripts under examples/sequences/ exit 0 on numpy (run from their directory, MPLBACKEND=Agg)."""
    folder = os.path.join(common.ROOT, 'examples', 'sequences')
    proc = common.run([sys.executable, script], cwd = folder, timeout = 5400)
    assert proc.returncode == 0, proc.stdout[-1500:] + proc.stderr[-2500:]
