# -*- coding: utf-8 -*-
"""REFAC-010 AC-17: tests/acceptance/REFAC-007/test_recorded.py after its change (spec section 7). The changed test file is run
as it is; it is also run on copies whose recorded data were perturbed, to show which comparisons are exact and which have
the tolerance of 1e-9 relative plus 1e-9 absolute."""

import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

import r10common as common

R7   = os.path.join(common.ROOT, 'tests', 'acceptance', 'REFAC-007')
DATA = 'recorded_23a88c2.json'
FILES = ['a7common.py', 'conftest.py', 'test_recorded.py', DATA]


def pytest_run(path, kind = None):
    """ run the test file, or only the two training tests (both modes) of `kind` """
    targets = [path] if kind is None else ['{}::test_ac10_training_gives_the_recorded_numbers[{}-{}]'.format(path, kind, m) for m in ('manual', 'auto')]
    cmd = [sys.executable, '-m', 'pytest'] + targets + ['-q', '-p', 'no:cacheprovider', '-c', os.path.join(common.ROOT, 'pytest.ini'), '-rA']
    return common.run(cmd, timeout = 1500)


def test_ac17_the_changed_test_file_passes():
    """AC-17: tests/acceptance/REFAC-007/test_recorded.py passes (all 7 tests: the data-file test and six training comparisons)."""
    proc = pytest_run(os.path.join(R7, 'test_recorded.py'))
    assert proc.returncode == 0, proc.stdout[-2500:] + proc.stderr[-1000:]
    assert last_line(proc).startswith('7 passed'), proc.stdout[-500:]


def test_ac17_the_recorded_data_file_is_byte_identical_to_the_committed_one():
    """AC-17: recorded_23a88c2.json is byte-identical to the file at commit e2a2e47."""
    committed = subprocess.run(['git', 'show', 'e2a2e47:tests/acceptance/REFAC-007/' + DATA], capture_output = True, cwd = common.ROOT)
    assert committed.returncode == 0, committed.stderr
    with open(os.path.join(R7, DATA), 'rb') as f:
        assert f.read() == committed.stdout


def test_ac17_the_other_refac007_files_are_untouched_except_test_recorded():
    """AC-17 / spec 7: against e2a2e47 only tests/acceptance/REFAC-007/test_recorded.py differs in the REFAC-007 folder
    (the lock file is the human's); test_static.py also differs since REL-001, in its version test only, which REL-001 AC-06 checks."""
    proc = subprocess.run(['git', 'diff', '--name-only', 'e2a2e47', '--', 'tests/acceptance/REFAC-007'],
                          capture_output = True, text = True, cwd = common.ROOT)
    assert proc.returncode == 0, proc.stderr
    changed = [l for l in proc.stdout.splitlines() if l.strip()]
    assert set(changed) <= {'tests/acceptance/REFAC-007/test_recorded.py', 'tests/acceptance/REFAC-007/test_static.py'}, changed


def perturbed_copy(tmp_path, kind, factor = None, ulp = False):
    """ a copy of the REFAC-007 folder files with the recorded parameter 0 value 0 of `kind` (both modes) scaled by factor, or
    moved by one ulp """
    for name in FILES:
        shutil.copy(os.path.join(R7, name), tmp_path / name)
    with open(tmp_path / DATA) as f:
        data = json.load(f)
    for mode in ('manual', 'auto'):
        hexes = data[kind][mode]['parameters'][0][2]
        value = float.fromhex(hexes[0])
        new   = float(np.nextafter(value, np.inf)) if ulp else value * factor if value != 0 else 1e-3
        hexes[0] = new.hex()
    with open(tmp_path / DATA, 'w') as f:
        json.dump(data, f, indent = 1)
    return str(tmp_path / 'test_recorded.py')


def last_line(proc):
    return proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ''


@pytest.mark.parametrize('kind', ['mlp', 'cnn'])
def test_ac17_mlp_and_cnn_comparisons_are_still_exact(tmp_path, kind):
    """AC-17: the MLP and the CNN contain no recurrent layer and no sigmoid, so their comparison stays bit-for-bit: a recorded
    value moved by one unit in the last place makes the training test of that model fail (in both modes)."""
    path = perturbed_copy(tmp_path, kind, ulp = True)
    proc = pytest_run(path, kind)
    assert proc.returncode != 0, proc.stdout[-1500:]
    assert last_line(proc).startswith('2 failed'), proc.stdout[-1500:]


def test_ac17_lstm_comparison_has_the_tolerance(tmp_path):
    """AC-17 / spec 7: for the LSTM model (recurrent layer and sigmoid) a recorded value off by 1e-11 relative is still accepted."""
    path = perturbed_copy(tmp_path, 'lstm', factor = 1. + 1e-11)
    proc = pytest_run(path, 'lstm')
    assert proc.returncode == 0, proc.stdout[-1500:]
    assert last_line(proc).startswith('2 passed'), proc.stdout[-800:]


def test_ac17_lstm_comparison_is_not_vacuous(tmp_path):
    """AC-17 / spec 7: for the LSTM model a recorded value off by 1e-6 relative is rejected (the tolerance is 1e-9 plus 1e-9)."""
    path = perturbed_copy(tmp_path, 'lstm', factor = 1. + 1e-6)
    proc = pytest_run(path, 'lstm')
    assert proc.returncode != 0 and last_line(proc).startswith('2 failed'), proc.stdout[-1500:]
