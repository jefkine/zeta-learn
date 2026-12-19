# -*- coding: utf-8 -*-
"""FEAT-017 AC-10: the other suites pass, each in its own pytest process (all of these tests are marked slow).

Run: tests/unit, tests/integration, tests/regression and tests/test_conv_pool.py (default configuration), and the quick set (`-m "not slow"`) of
every earlier acceptance suite that contains tests: FEAT-001 to FEAT-015, REFAC-004 to REFAC-010 and REL-001 (REFAC-001 to REFAC-003 hold no tests; the
REFAC-004 suite carries them). The subprocess imports the ztlearn of the tree under test (PYTHONPATH is the repository root). A run passes when it
exits 0 and its last line reports passed tests with no failed or error count."""

import re

import pytest

import f17common as common

pytestmark = pytest.mark.slow

EARLIER = ['FEAT-{:03d}'.format(n) for n in range(1, 16)] + ['REFAC-{:03d}'.format(n) for n in range(4, 11)] + ['REL-001']


def assert_passed(proc):
    code, out, err = common.text_of(proc)
    tail = out[-3000:] + err[-1000:]
    assert code == 0, tail
    last = out.strip().splitlines()[-1]
    assert re.search(r'\b\d+ passed\b', last), tail
    for word in ('failed', 'error'):
        assert word not in last, last


@pytest.mark.parametrize('target', ['tests/unit', 'tests/integration', 'tests/regression', 'tests/test_conv_pool.py'])
def test_ac10_unit_integration_regression_and_conv_pool_suites_pass(target):
    """AC-10: the suite passes in its own pytest process."""
    assert_passed(common.run(common.pytest_cmd([target]), timeout = 5400))


@pytest.mark.parametrize('suite', EARLIER)
def test_ac10_the_quick_set_of_every_earlier_acceptance_suite_passes(suite):
    """AC-10: pytest tests/acceptance/<suite> -m "not slow" passes in its own process (at least one test passed, none failed), including REL-001 with its relaxed pin."""
    assert_passed(common.run(common.pytest_cmd(['tests/acceptance/' + suite], ['-m', 'not slow']), timeout = 5400))
