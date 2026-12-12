# -*- coding: utf-8 -*-
"""REFAC-007 AC-12: earlier suites run as subprocesses (marked slow)."""

import re
import sys

import pytest

import a7common as common


def pytest_run(paths, extra_env = None):
    return common.run([sys.executable, '-m', 'pytest'] + paths + ['-q', '-p', 'no:cacheprovider'], extra_env = extra_env)


def assert_all_passed(proc):
    tail = proc.stdout[-2500:] + proc.stderr[-1000:]
    assert proc.returncode == 0, tail
    last = [l for l in proc.stdout.strip().splitlines() if re.search(r'\bin [0-9.]+s\b', l)][-1]
    assert re.search(r'\b\d+ passed\b', last), tail
    assert not re.search(r'\b(failed|errors?)\b', last), tail


def assert_env_is_auto():
    proc = common.run([sys.executable, '-c', "from ztlearn import backend as B; print('MODE=' + B.get_differentiation())"],
                      extra_env = {'ZTLEARN_DIFF': 'auto'})
    assert proc.returncode == 0 and 'MODE=auto' in proc.stdout, proc.stderr[-1500:]


@pytest.mark.slow
@pytest.mark.parametrize('target', ['tests/unit', 'tests/regression', 'tests/test_conv_pool.py', 'tests/acceptance/REFAC-004',
                                    'tests/acceptance/REFAC-005', 'tests/acceptance/REFAC-006'])
def test_ac12_default_mode_suites_pass(target):
    """AC-12: in the default mode the unit, regression, conv/pool suites and the REFAC-004, 005 and 006 acceptance suites
    pass."""
    assert_all_passed(pytest_run([target]))


@pytest.mark.slow
@pytest.mark.parametrize('target', ['tests/unit', 'tests/regression', 'tests/acceptance/REFAC-005'])
def test_ac12_suites_pass_with_ztlearn_diff_auto(target):
    """AC-12: with ZTLEARN_DIFF=auto the unit and regression suites and the REFAC-005 acceptance suite pass."""
    assert_env_is_auto()
    assert_all_passed(pytest_run([target], extra_env = {'ZTLEARN_DIFF': 'auto'}))
