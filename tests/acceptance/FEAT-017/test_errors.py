# -*- coding: utf-8 -*-
"""FEAT-017 AC-04 (FR-02, D3, sections 5, 8 and 9): errors. `log` that is not a bool (None, 0, 1, 'no', 0.0, []) and verbose = True with
log = False raise ValueError naming `log` (and `verbose` for the contradiction) before any batch is run, for fit and evaluate, with the arguments
given by keyword and by position. "Before any batch": afterwards every parameter is bit-identical to what it was, the next draw of B.uniform
equals the first draw after B.seed with the same seed (the call consumed no random number: no shuffle), and nothing of a batch (a TRAINING or
VALIDATION line, the progress bar) was printed. numpy and torch, each in its own subprocess."""

import functools

import pytest

import f17common as common

NAMES    = ['None', 'zero', 'one', 'no', 'float', 'list']
CALLS    = ['fit', 'fit_positional', 'evaluate', 'evaluate_positional']
ALL_CASE = ['{}/{}'.format(c, n) for c in CALLS for n in NAMES + ['verbose-with-log-false']]
BATCH_OUTPUT = ['TRAINING:', 'VALIDATION:', 'Computing']


@functools.lru_cache(maxsize = None)
def errors(backend):
    return common.scenario(['errors'], backend, 'manual')[1]


@pytest.mark.parametrize('backend', ['numpy', 'torch'])
@pytest.mark.parametrize('case', ALL_CASE)
def test_ac04_the_call_raises_value_error_naming_log(backend, case):
    """AC-04: ValueError (not another type, and not no error) whose message names `log`; for verbose = True with log = False it names `verbose` too."""
    r = errors(backend)[case]
    assert r['error_type'] == 'ValueError', r
    assert 'log' in r['message'], r
    if case.endswith('verbose-with-log-false'):
        assert 'verbose' in r['message'], r


@pytest.mark.parametrize('backend', ['numpy', 'torch'])
@pytest.mark.parametrize('case', ALL_CASE)
def test_ac04_no_batch_was_run_before_the_error(backend, case):
    """AC-04: the parameters are bit-identical afterwards, the next B.uniform draw is the one of a fresh B.seed, and no batch line or progress bar was printed."""
    r = errors(backend)[case]
    assert r['error_type'] == 'ValueError', r
    assert r['unchanged'] is True, 'a parameter changed: a batch was run'
    assert r['draw_fresh'] is True, 'the generator was used: a batch (or a shuffle) was run'
    for word in BATCH_OUTPUT:
        assert word not in r['stdout'] + r['stderr'], (word, r['stdout'])


def test_ac04_the_error_check_is_not_vacuous():
    """AC-04 (control of the scenario): there are 28 error cases (4 calls, 6 non-bool values and the contradiction), each reported; the report never says that a case ran without error."""
    report = errors('numpy')
    assert sorted(report) == sorted(ALL_CASE) and len(report) == 28
    assert all(r['error_type'] is not None for r in report.values())
