# -*- coding: utf-8 -*-
"""FEAT-016 AC-15: unit, integration, regression, tests/test_conv_pool.py and the quick set (not slow) of every earlier acceptance suite (including REFAC-011),
each in its own pytest process (all marked slow). The subprocess imports the ztlearn of the tree under test."""

import os
import re
import sys

import pytest

import f16common as common

pytestmark = pytest.mark.slow

SUITES = sorted(d for d in os.listdir(os.path.join(common.ROOT, 'tests', 'acceptance'))
                if os.path.isdir(os.path.join(common.ROOT, 'tests', 'acceptance', d)) and any(f.startswith('test_') and f.endswith('.py') for f in os.listdir(os.path.join(common.ROOT, 'tests', 'acceptance', d))) and d not in ('FEAT-016', '__pycache__'))
CONFIGS = {'numpy': {}, 'numpy-auto': {'ZTLEARN_DIFF': 'auto'}, 'torch': {'ZTLEARN_BACKEND': 'torch'}, 'torch-auto': {'ZTLEARN_BACKEND': 'torch', 'ZTLEARN_DIFF': 'auto'}}


def run(targets, extra = (), env_extra = None):
    return common.run(common.pytest_cmd(targets, extra), timeout = 5400, extra_env = env_extra)


def assert_passed(proc):
    tail = proc.stdout[-3000:] + proc.stderr[-1000:]
    last = (proc.stdout.strip().splitlines() or [''])[-1]
    assert proc.returncode == 0 and re.search(r'\d+ passed', last), tail
    for word in ('failed', 'error', 'xfailed', 'xpassed'):
        assert word not in last, last


def test_ac15_the_list_of_earlier_suites_is_not_empty():
    """AC-15 (control): more than 20 folders, REFAC-011 among them."""
    assert len(SUITES) > 20 and 'REFAC-011' in SUITES and 'FEAT-017' in SUITES


@pytest.mark.parametrize('config', list(CONFIGS))
def test_ac15_unit_and_regression_suites_pass(config):
    """AC-15: tests/unit and tests/regression pass in numpy / torch x manual / auto."""
    assert_passed(run(['tests/unit', 'tests/regression'], env_extra = CONFIGS[config]))


def test_ac15_integration_and_conv_pool_pass():
    """AC-15: tests/integration and tests/test_conv_pool.py pass."""
    assert_passed(run(['tests/integration', 'tests/test_conv_pool.py']))


@pytest.mark.parametrize('suite', SUITES)
def test_ac15_the_quick_set_of_each_earlier_acceptance_suite_passes(suite):
    """AC-15: pytest tests/acceptance/<suite> -m "not slow" passes in its own process."""
    assert_passed(run(['tests/acceptance/' + suite], ['-m', 'not slow']))
