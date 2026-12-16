# -*- coding: utf-8 -*-
"""FEAT-008 AC-10: earlier suites, run as subprocesses. All of them are marked slow (FEAT-007 runs FEAT-006, ... down to REFAC-010; the
chain takes 20 minutes or more)."""

import os
import re
import subprocess
import sys

import pytest

import f8common as common

pytestmark = pytest.mark.slow

CONFIGS = {
    'numpy'      : {},
    'numpy-auto' : {'ZTLEARN_DIFF': 'auto'},
    'torch'      : {'ZTLEARN_BACKEND': 'torch'},
    'torch-auto' : {'ZTLEARN_BACKEND': 'torch', 'ZTLEARN_DIFF': 'auto'},
}

RESULT_RE = re.compile(r'^(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\s+(\S+::.+?)(?:\s+-\s.*)?$')


def pytest_run(targets, extra_env = None):
    env = {k: v for k, v in os.environ.items() if k not in ('ZTLEARN_BACKEND', 'ZTLEARN_DIFF', 'PYTHONHASHSEED')}
    env['PYTHONPATH'] = os.pathsep.join([common.ROOT, env.get('PYTHONPATH', '')])
    env['MPLBACKEND'] = 'Agg'
    env.update(extra_env or {})
    cmd = [sys.executable, '-m', 'pytest'] + list(targets) + ['-q', '-p', 'no:cacheprovider', '-rA']
    return subprocess.run(cmd, capture_output = True, text = True, env = env, cwd = common.ROOT, timeout = 5400)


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
def test_ac10_unit_and_regression_suites_pass(config):
    """AC-10: tests/unit and tests/regression pass in numpy / torch x manual / auto, every result PASSED."""
    assert_all_passed(pytest_run(['tests/unit', 'tests/regression'], CONFIGS[config]))


def test_ac10_integration_and_conv_pool_pass():
    """AC-10: tests/integration and tests/test_conv_pool.py pass (default configuration, every result PASSED)."""
    assert_all_passed(pytest_run(['tests/integration', 'tests/test_conv_pool.py']))


def test_ac10_feat007_passes():
    """AC-10: tests/acceptance/FEAT-007 passes in the default configuration (it runs the earlier suites)."""
    proc = pytest_run(['tests/acceptance/FEAT-007'])
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-1000:]
    last = proc.stdout.strip().splitlines()[-1]
    assert 'passed' in last and 'failed' not in last and 'error' not in last, last
