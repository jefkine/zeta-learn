# -*- coding: utf-8 -*-
"""REFAC-011 AC-08: unit, integration, regression, tests/test_conv_pool.py and the quick set (not slow) of every earlier acceptance suite, each in its own
pytest process (all marked slow). 'Earlier' means every folder of tests/acceptance except this one and FEAT-016 (prepared with this task and
implemented after it). The subprocess imports the ztlearn of the tree under test."""

import os
import re
import subprocess
import sys

import pytest

import r11common as common

pytestmark = pytest.mark.slow

SUITES = sorted(d for d in os.listdir(os.path.join(common.ROOT, 'tests', 'acceptance'))
                if os.path.isdir(os.path.join(common.ROOT, 'tests', 'acceptance', d)) and any(f.startswith('test_') and f.endswith('.py') for f in os.listdir(os.path.join(common.ROOT, 'tests', 'acceptance', d))) and d not in ('REFAC-011', 'FEAT-016', '__pycache__'))
CONFIGS = {'numpy': {}, 'numpy-auto': {'ZTLEARN_DIFF': 'auto'}, 'torch': {'ZTLEARN_BACKEND': 'torch'}, 'torch-auto': {'ZTLEARN_BACKEND': 'torch', 'ZTLEARN_DIFF': 'auto'}}


def run(targets, extra = (), env_extra = None):
    env = {k: v for k, v in os.environ.items() if k not in ('ZTLEARN_BACKEND', 'ZTLEARN_DIFF', 'PYTHONHASHSEED')}
    env['PYTHONPATH'] = common.ROOT + os.pathsep + env.get('PYTHONPATH', '')
    env['MPLBACKEND'] = 'Agg'
    env.update(env_extra or {})
    return subprocess.run([sys.executable, '-m', 'pytest'] + list(targets) + ['-q', '-p', 'no:cacheprovider'] + list(extra), cwd = common.ROOT, env = env,
                          capture_output = True, text = True, timeout = 5400)


def assert_passed(proc, allow_skipped = False):
    tail = proc.stdout[-3000:] + proc.stderr[-1000:]
    last = (proc.stdout.strip().splitlines() or [''])[-1]
    assert proc.returncode == 0 and re.search(r'\d+ passed', last), tail
    # the quick sets of REFAC-005 and REFAC-008 skip by design (they always have); unit, regression and integration print no skip today and may not
    for word in ('failed', 'error', 'xfailed', 'xpassed') + (() if allow_skipped else ('skipped',)):
        assert word not in last, last


def test_ac08_the_list_of_earlier_suites_is_not_empty():
    """AC-08 (control): the earlier suites were found (more than 20 folders)."""
    assert len(SUITES) > 20 and 'FEAT-015' in SUITES and 'FEAT-017' in SUITES and 'REL-001' in SUITES


@pytest.mark.parametrize('config', list(CONFIGS))
def test_ac08_unit_and_regression_suites_pass(config):
    """AC-08: tests/unit and tests/regression pass in numpy / torch x manual / auto."""
    assert_passed(run(['tests/unit', 'tests/regression'], env_extra = CONFIGS[config]))


def test_ac08_integration_and_conv_pool_pass():
    """AC-08: tests/integration and tests/test_conv_pool.py pass."""
    assert_passed(run(['tests/integration', 'tests/test_conv_pool.py']))


@pytest.mark.parametrize('suite', SUITES)
def test_ac08_the_quick_set_of_each_earlier_acceptance_suite_passes(suite):
    """AC-08: pytest tests/acceptance/<suite> -m "not slow" passes in its own process."""
    assert_passed(run(['tests/acceptance/' + suite], ['-m', 'not slow']), allow_skipped = True)
