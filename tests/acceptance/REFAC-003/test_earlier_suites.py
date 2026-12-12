# -*- coding: utf-8 -*-
"""REFAC-003 AC-18, AC-19, AC-23: the earlier suites and the benchmark still work."""

import json
import os
import re
import subprocess
import sys

import pytest

from refac003_common import ROOT

BASE_COMMIT = 'cd5a1c6'


def run(args, timeout = 3000, extra_env = None):
    env = dict(os.environ)
    env['PYTHONPATH'] = ROOT + os.pathsep + env.get('PYTHONPATH', '')
    env.update(extra_env or {})
    return subprocess.run(args, cwd = ROOT, capture_output = True, text = True, timeout = timeout, env = env)


def summary_counts(output):
    """ counts from the last pytest summary line, e.g. '137 passed, 2 warnings in 12.3s' """
    line = [l for l in output.strip().splitlines() if re.search(r'\bin [0-9.]+s\b', l)][-1]
    return {word: int(n) for n, word in re.findall(r'(\d+) (passed|failed|errors?|skipped|xfailed|xpassed|deselected)', line)}


# ------------------------------------------------------------------ AC-18

@pytest.mark.slow
def test_ac18_refac002_acceptance_files_unchanged_since_base_commit():
    """AC-18: the files of tests/acceptance/REFAC-002 are unchanged from commit cd5a1c6."""
    diff = run(['git', 'diff', '--stat', BASE_COMMIT, '--', 'tests/acceptance/REFAC-002'])
    assert diff.returncode == 0, diff.stderr
    assert diff.stdout.strip() == '', diff.stdout
    status = run(['git', 'status', '--porcelain', '--', 'tests/acceptance/REFAC-002'])
    assert status.stdout.strip() == '', status.stdout


@pytest.mark.slow
def test_ac18_refac002_lock_still_verifies():
    """AC-18: scripts/check-acceptance-lock.sh REFAC-002 exits 0."""
    proc = run(['bash', 'scripts/check-acceptance-lock.sh', 'REFAC-002'], extra_env = {'PYTHON': sys.executable})
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.slow
def test_ac18_refac002_acceptance_suite_passes():
    """AC-18: pytest tests/acceptance/REFAC-002 -q, slow tests included, passes."""
    proc = run([sys.executable, '-m', 'pytest', 'tests/acceptance/REFAC-002', '-q', '-p', 'no:cacheprovider'], timeout = 3600)
    counts = summary_counts(proc.stdout)
    assert proc.returncode == 0, proc.stdout[-3000:]
    assert counts.get('passed', 0) > 0
    for key in ('failed', 'error', 'errors'):
        assert counts.get(key, 0) == 0, counts


# ------------------------------------------------------------------ AC-19

@pytest.mark.slow
def test_ac19_unit_suite_all_pass():
    """AC-19: pytest tests/unit -q -rA exits 0: no failed, errors, skipped, xfailed or xpassed; >= 137 passed."""
    proc = run([sys.executable, '-m', 'pytest', 'tests/unit', '-q', '-rA', '-p', 'no:cacheprovider'])
    assert proc.returncode == 0, proc.stdout[-3000:]
    counts = summary_counts(proc.stdout)
    for key in ('failed', 'error', 'errors', 'skipped', 'xfailed', 'xpassed'):
        assert counts.get(key, 0) == 0, counts
    assert counts.get('passed', 0) >= 137, counts


@pytest.mark.slow
def test_ac19_conv_pool_suite_reports_32_passed():
    """AC-19: pytest tests/test_conv_pool.py -q reports 32 passed."""
    proc = run([sys.executable, '-m', 'pytest', 'tests/test_conv_pool.py', '-q', '-p', 'no:cacheprovider'])
    assert proc.returncode == 0, proc.stdout[-3000:]
    assert '32 passed' in proc.stdout, proc.stdout[-500:]


@pytest.mark.parametrize('module', ['ztlearn.utils', 'ztlearn.utils.im2col_utils'])
@pytest.mark.parametrize('name', ['im2col', 'col2im', 'im2col_indices', 'col2im_indices', 'get_pad', 'pad_inputs',
                                  'get_window_dims'])
def test_ac19_moved_names_still_importable(module, name):
    """AC-19: ztlearn.utils and ztlearn.utils.im2col_utils still export the seven names."""
    import importlib
    assert callable(getattr(importlib.import_module(module), name))


# ------------------------------------------------------------------ AC-23

@pytest.mark.slow
def test_ac23_benchmark_runs_with_runtime_warnings_as_errors(tmp_path):
    """AC-23: benchmarks/cnn_batch.py --size 8 --repeats 2 --warmup 1 --json PATH exits 0 under
    -W error::RuntimeWarning and writes JSON in the REFAC-001 format."""
    out  = tmp_path / 'bench.json'
    proc = run([sys.executable, '-W', 'error::RuntimeWarning', 'benchmarks/cnn_batch.py', '--size', '8',
                '--repeats', '2', '--warmup', '1', '--json', str(out)])
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert 'cnn_8x8' in proc.stdout
    data = json.loads(out.read_text())
    assert isinstance(data['numpy_version'], str) and isinstance(data['cpu_count'], int)
    assert len(data['results']) == 1
    r = data['results'][0]
    assert (r['model'], r['input_size'], r['batch_size'], r['dtype'], r['optimizer']) == ('cnn_8x8', 8, 128, 'float64', 'adam')
    assert r['repeats'] == 2 and r['warmup'] == 1
    assert len(r['times_ms']) == 2 and all(t > 0 for t in r['times_ms'])
    assert r['min_ms'] == pytest.approx(min(r['times_ms'])) and r['median_ms'] == pytest.approx(sum(r['times_ms']) / 2)
