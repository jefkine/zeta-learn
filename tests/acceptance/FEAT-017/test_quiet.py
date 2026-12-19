# -*- coding: utf-8 -*-
"""FEAT-017 AC-02 (FR-02, section 5, section 8): with log = False, fit and evaluate write nothing to standard output or standard error (captured at
the file-descriptor level inside the subprocess, so that a progress bar that writes a carriage return and no newline is seen), with and without
validation data, and return statistics equal to those of a log = True call from the same weights and the same seed. numpy in manual and auto mode,
and torch in both modes (each in its own subprocess with ZTLEARN_BACKEND set).

scenario.py quiet runs seven calls (fit, fit with validation data, fit without shuffling, fit with `log` given by position, evaluate, evaluate without
shuffling, evaluate with `log` by position); each is run twice on a freshly built model of the same weights (B.seed) with B.seed before the call:
with log = False and with log = True. The log = True run is the control: its capture must show the logging, so that a capture that sees nothing
cannot pass the test."""

import functools

import pytest

import f17common as common

CALLS = ['fit', 'fit_validation', 'fit_no_shuffle', 'fit_positional_log', 'evaluate', 'evaluate_no_shuffle', 'evaluate_positional_log']


@functools.lru_cache(maxsize = None)
def quiet(backend, mode):
    return common.scenario(['quiet'], backend, mode)[1]


@pytest.mark.parametrize('backend, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('call', CALLS)
def test_ac02_log_false_writes_nothing_to_stdout_or_stderr(backend, mode, call):
    """AC-02: the call with log = False raises nothing, and its standard output and standard error (file-descriptor level) are empty strings: no START, FINISH or TIMER line, no progress bar, no blank line."""
    r = quiet(backend, mode)[call]
    assert r['error_False'] is None, r['error_False']
    assert r['stdout_False'] == '', repr(r['stdout_False'])
    assert r['stderr_False'] == '', repr(r['stderr_False'])


@pytest.mark.parametrize('backend, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('call', CALLS)
def test_ac02_the_control_with_log_true_does_print(backend, mode, call):
    """AC-02 (control of the capture): the same call with log = True prints START:, FINISH: and TIMER: lines and the progress bar, in the same capture, so that an empty capture above means that nothing was printed."""
    r = quiet(backend, mode)[call]
    assert r['error_True'] is None, r['error_True']
    for word in common.NOISE:
        assert word in r['stdout_True'], (word, r['stdout_True'])


@pytest.mark.parametrize('backend, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('call', CALLS)
def test_ac02_log_false_returns_the_statistics_of_log_true_from_the_same_weights_and_seed(backend, mode, call):
    """AC-02 / section 5: the returned dictionary has the same keys, the same list lengths and the same values (within 1e-12) with log = False as with log = True, built and seeded the same way."""
    r = quiet(backend, mode)[call]
    quiet_stats, logged_stats = r['stats_False'], r['stats_True']
    assert quiet_stats and sorted(quiet_stats) == sorted(logged_stats)
    for key, want in logged_stats.items():
        got = quiet_stats[key]
        if isinstance(want, list):
            assert len(got) == len(want), key
            assert got == pytest.approx(want, rel = 1e-12, abs = 1e-12), key
        else:
            assert got == pytest.approx(want, rel = 1e-12, abs = 1e-12), key


@pytest.mark.parametrize('call', ['fit_validation', 'evaluate'])
def test_ac02_the_statistics_have_the_documented_entries(call):
    """AC-02: fit with validation data returns three epoch values for train_loss, train_acc, valid_loss and valid_acc; evaluate returns valid_batches = 3 and three batch values (12 samples, batch size 5); the same with log = False."""
    r = quiet('numpy', 'manual')[call]
    stats = r['stats_False']
    if call == 'fit_validation':
        assert all(len(stats[k]) == 3 for k in ('train_loss', 'train_acc', 'valid_loss', 'valid_acc')), stats
    else:
        assert stats['valid_batches'] == 3 and len(stats['valid_loss']) == 3 and len(stats['valid_acc']) == 3, stats


@pytest.mark.parametrize('backend, mode', [('numpy', 'manual'), ('torch', 'manual')], ids = ['numpy-manual', 'torch-manual'])
def test_ac02_an_error_inside_the_call_propagates_and_nothing_is_printed(backend, mode):
    """AC-02 / section 8: fit and evaluate with log = False on a model that was not compiled raise the RuntimeError of the library (called before compile) and print nothing on standard output or standard error."""
    _, report = common.scenario(['uncompiled'], backend, mode)
    for name in ('fit', 'evaluate'):
        r = report[name]
        assert r['error_type'] == 'RuntimeError' and 'compile' in r['message'], r
        assert r['stdout'] == '' and r['stderr'] == '', r
