# -*- coding: utf-8 -*-
"""REFAC-009 AC-01 to AC-04, AC-10: tests/unit and tests/regression run as subprocesses in four configurations
(numpy, numpy + ZTLEARN_DIFF=auto, torch, torch + auto). All of them are marked slow."""

import sys

import pytest

import b9common as common

pytestmark = pytest.mark.slow

_cache = {}


def suite_run(config):
    if config not in _cache:
        cmd = common.pytest_cmd(common.TARGETS, ['-rA'])
        proc = common.run(cmd, extra_env = common.CONFIGS[config])
        proc.results = common.parse_results(proc.stdout)
        _cache[config] = proc
    return _cache[config]


def assert_all_passed(proc):
    tail = proc.stdout[-3000:] + proc.stderr[-1000:]
    assert proc.returncode == 0, tail
    statuses = set(proc.results.values())
    assert proc.results and statuses == {'PASSED'}, (statuses, tail)
    last = common.summary_line(proc.stdout)
    assert 'passed' in last, tail
    for word in ('failed', 'error', 'skipped', 'xfailed', 'xpassed', 'deselected'):
        assert word not in last, last
    # the number of PASSED lines equals the number the runner counted
    import re
    n = int(re.search(r'(\d+) passed', last).group(1))
    assert n == len(proc.results), (n, len(proc.results))


def test_ac01_default_configuration_all_passed():
    """AC-01: default configuration, exit 0 and every result PASSED."""
    assert_all_passed(suite_run('numpy'))


def test_ac02_torch_all_passed():
    """AC-02: ZTLEARN_BACKEND=torch, exit 0 and every result PASSED."""
    assert_all_passed(suite_run('torch'))


def test_ac03_torch_auto_all_passed():
    """AC-03: ZTLEARN_BACKEND=torch ZTLEARN_DIFF=auto, exit 0 and every result PASSED."""
    assert_all_passed(suite_run('torch-auto'))


def test_ac03_numpy_auto_all_passed():
    """AC-03: ZTLEARN_DIFF=auto on numpy, exit 0 and every result PASSED."""
    assert_all_passed(suite_run('numpy-auto'))


@pytest.mark.parametrize('config', list(common.CONFIGS))
def test_ac04_stored_ids_are_collected(config):
    """AC-04: every one of the 368 ids collected at e52c32d is still collected, in each configuration."""
    proc = common.run(common.pytest_cmd(common.TARGETS, ['--collect-only']), extra_env = common.CONFIGS[config])
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-1000:]
    now = set(common.parse_collected(proc.stdout))
    missing = [i for i in common.stored_ids() if i not in now]
    assert not missing, missing


def test_ac04_stored_list_has_368_distinct_ids():
    """AC-04: the stored list is the 368 ids of the spec (and includes the ids the locked REFAC-004 suite names)."""
    ids = common.stored_ids()
    assert len(ids) == 368 and len(set(ids)) == 368
    for name in ['tests/unit/test_layer_gradients.py::test_input_gradient[Dense]',
                 'tests/unit/test_layer_gradients.py::test_parameter_gradient[Dense-weights]',
                 'tests/unit/test_activation_gradients.py::test_derivative[tanh]',
                 'tests/unit/test_objective_gradients.py::test_derivative[MeanSquaredError]',
                 'tests/unit/test_optimizer_steps.py::test_three_steps[sgd]']:
        assert name in ids, name


def test_ac10_default_run_without_torch():
    """AC-10: with torch made unimportable the default run still exits 0 with every result PASSED."""
    code = common.BLOCKER + """
import pytest
sys.exit(pytest.main({!r}))
""".format(['tests/unit', 'tests/regression', '-q', '-rA', '-p', 'no:cacheprovider'])
    proc = common.run([sys.executable, '-c', code])
    proc.results = common.parse_results(proc.stdout)
    assert_all_passed(proc)
