# -*- coding: utf-8 -*-
"""FEAT-005 AC-16: earlier suites, run as subprocesses. All of them are marked slow (FEAT-004 runs FEAT-003, which runs FEAT-002, which runs FEAT-001, which
runs REFAC-010 and, through it, the earlier suites; the chain takes about 20 minutes or more)."""

import re

import pytest

import f5common as common

pytestmark = pytest.mark.slow

CONFIGS = {
    'numpy'      : {},
    'numpy-auto' : {'ZTLEARN_DIFF': 'auto'},
    'torch'      : {'ZTLEARN_BACKEND': 'torch'},
    'torch-auto' : {'ZTLEARN_BACKEND': 'torch', 'ZTLEARN_DIFF': 'auto'},
}

RESULT_RE = re.compile(r'^(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\s+(\S+::.+?)(?:\s+-\s.*)?$')


def pytest_run(targets, extra_env = None):
    return common.run(common.pytest_cmd(targets, ['-rA']), extra_env = extra_env, timeout = 5400)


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
def test_ac16_unit_and_regression_suites_pass(config):
    """AC-16: tests/unit and tests/regression pass in numpy / torch x manual / auto, every result PASSED."""
    assert_all_passed(pytest_run(['tests/unit', 'tests/regression'], CONFIGS[config]))


def test_ac16_integration_and_conv_pool_pass():
    """AC-16: tests/integration and tests/test_conv_pool.py pass (default configuration, every result PASSED)."""
    assert_all_passed(pytest_run(['tests/integration', 'tests/test_conv_pool.py']))


def test_ac16_feat004_passes():
    """AC-16: tests/acceptance/FEAT-004 passes in the default configuration (it runs FEAT-003 and, through it, the earlier suites)."""
    proc = pytest_run(['tests/acceptance/FEAT-004'])
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-1000:]
    last = proc.stdout.strip().splitlines()[-1]
    assert 'passed' in last and 'failed' not in last and 'error' not in last, last
