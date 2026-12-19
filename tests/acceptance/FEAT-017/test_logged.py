# -*- coding: utf-8 -*-
"""FEAT-017 AC-03 (FR-03): with log = True and with log omitted, the captured output of fit and evaluate equals the output stored from ca25cee
(logged_ca25cee.json, made by gen_stored.py from a git archive of that commit) after the time stamps and durations are replaced by a placeholder,
for verbose False and True, with and without validation data. The output is compared as a whole, byte for byte (blank lines and the carriage
returns of the progress bar included), and the returned statistics equal the stored ones.

Numbers in the verbose lines are compared as printed: the model is a small float64 network on data from a closed formula, so they are the same on the
same library; a change of the printed format or of the arithmetic of the loop shows here."""

import pytest

import f17common as common

STORED = common.stored('logged_ca25cee.json')
CASES  = ['fit', 'fit_validation', 'fit_verbose', 'fit_validation_verbose', 'evaluate', 'evaluate_verbose']


def test_ac03_the_stored_data_is_that_of_ca25cee():
    """AC-03 (data): the stored output of every case starts with a blank line, a START line and ends with the TIMER line and a blank line, no time stamp or duration is left in it, and the verbose cases hold their per-batch lines."""
    for case in CASES:
        out = STORED[case]['output']
        assert out.startswith('\nSTART: <TIME>\n\n') and '\nFINISH: <TIME>\n\n' in out
        assert out.endswith(' operation took: <DURATION> (h:mm:ss) to complete.\n\n'), case
    assert STORED['fit_verbose']['output'].count('TRAINING: Epoch-') == 9
    assert STORED['fit_validation_verbose']['output'].count('VALIDATION: Epoch-') == 3
    assert STORED['evaluate_verbose']['output'].count('VALIDATION: Batch-') == 3
    assert '\rComputing: [' in STORED['fit']['output'] and '\rComputing: [' in STORED['evaluate']['output']


def test_ac03_the_normalisation_replaces_times_and_durations_and_nothing_else():
    """AC-03 (control of the placeholders): a sample with time stamps and durations (also with days) is normalised; a changed word, a missing blank line or a changed number is still different afterwards."""
    sample = '\nSTART: Sat, 19 Dec 2026 07:43:46\n\nx 0.5000\n\nFINISH: Mon, 01 Jan 2001 00:00:00\n\nTIMER: fit operation took: 1 day, 2:03:04 (h:mm:ss) to complete.\n\n'
    want   = '\nSTART: <TIME>\n\nx 0.5000\n\nFINISH: <TIME>\n\nTIMER: fit operation took: <DURATION> (h:mm:ss) to complete.\n\n'
    assert common.normalize(sample) == want
    assert common.normalize(sample.replace('0.5000', '0.5001')) != want
    assert common.normalize(sample.replace('\n\nTIMER', '\nTIMER')) != want
    assert common.normalize(sample.replace('TIMER', 'TIME')) != want


@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('variant', ['omitted', 'true'])
def test_ac03_the_output_equals_the_one_stored_from_ca25cee(case, variant):
    """AC-03: with log omitted and with log = True the output of the call (numpy, manual) equals the stored output exactly after normalisation, and the statistics equal the stored ones (within 1e-9)."""
    out, stats = common.scenario(['logged', case] + (['true'] if variant == 'true' else []))
    assert common.normalize(out) == STORED[case]['output']
    want = STORED[case]['stats']
    assert sorted(stats) == sorted(want)
    for key, value in want.items():
        assert stats[key] == pytest.approx(value, abs = 1e-9), key


def test_ac03_decorated_functions_of_other_modules_print_as_before():
    """AC-03 / section 7 (other decorated functions): LinearRegression.fit_OLS, decorated by LogIfBusy and without a log argument, prints exactly what it printed at ca25cee."""
    out, result = common.scenario(['decorator', 'fit_ols'])
    assert common.normalize(out) == STORED['decorator_fit_ols']['output']
    assert result == STORED['decorator_fit_ols']['result']
