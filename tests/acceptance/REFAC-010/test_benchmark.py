# -*- coding: utf-8 -*-
"""REFAC-010 AC-13: benchmarks/rnn_batch.py (spec 4.3), run as a subprocess under -W error::RuntimeWarning."""

import json
import os
import re
import sys

import pytest

import r10common as common

SCRIPT = os.path.join(common.ROOT, 'benchmarks', 'rnn_batch.py')
SMALL  = ['--steps', '6', '--units', '8', '--inputs', '5', '--batch-size', '4', '--repeats', '2', '--warmup', '1']
LINE   = re.compile(r'^(rnn|gru|lstm): median [0-9]+(\.[0-9]+)? ms, min [0-9]+(\.[0-9]+)? ms$', re.I)


def bench(tmp_path, extra = (), json_name = 'out.json'):
    path = tmp_path / json_name
    cmd  = [sys.executable, '-W', 'error::RuntimeWarning', SCRIPT] + SMALL + list(extra) + ['--json', str(path)]
    proc = common.run(cmd, timeout = 900)
    return proc, path


def entries(path):
    """ the result entries of the JSON, each merged over the top-level fields (like cnn_batch.py: top-level backend, a list of results) """
    with open(path) as f:
        data = json.load(f)
    top = {k: v for k, v in data.items() if k != 'results'}
    rows = data['results'] if isinstance(data.get('results'), list) else [data]
    return [dict(top, **row) for row in rows]


def check_run(proc, path, layers, backend_name, diff):
    assert proc.returncode == 0, proc.stdout[-1500:] + proc.stderr[-2500:]
    lines = [l for l in proc.stdout.splitlines() if l.strip()]
    assert len(lines) == len(layers), lines
    for line, layer in zip(lines, layers):
        assert LINE.match(line.strip()), line
        assert line.strip().lower().startswith(layer + ':'), line
    rows = entries(path)
    assert [r['layer'].lower() for r in rows] == layers
    for row in rows:
        for field in ('layer', 'truncate', 'backend', 'diff'):
            assert field in row, (field, sorted(row))
        assert row['backend'] == backend_name and row['diff'] == diff
        assert row['median_ms'] > 0 and row['min_ms'] > 0 and len(row['times_ms']) == 2
        for field in ('batch_size', 'dtype', 'optimizer', 'repeats', 'warmup'):
            assert field in row, field
        assert row['batch_size'] == 4 and row['repeats'] == 2 and row['warmup'] == 1 and row['dtype'] == 'float32'
    return rows


def test_ac13_default_run_numpy(tmp_path):
    """AC-13: exit 0 under -W error::RuntimeWarning, one line per layer (rnn, gru, lstm) in the stated format, JSON with layer,
    truncate, backend and diff fields."""
    proc, path = bench(tmp_path)
    rows = check_run(proc, path, ['rnn', 'gru', 'lstm'], 'numpy', 'manual')
    assert rows[0]['truncate'] == 5     # the default truncation of the spec


def test_ac13_torch_backend(tmp_path):
    """AC-13: the same with --backend torch."""
    proc, path = bench(tmp_path, ['--backend', 'torch'])
    check_run(proc, path, ['rnn', 'gru', 'lstm'], 'torch', 'manual')


def test_ac13_auto_mode(tmp_path):
    """AC-13: the same with --diff auto."""
    proc, path = bench(tmp_path, ['--diff', 'auto'])
    check_run(proc, path, ['rnn', 'gru', 'lstm'], 'numpy', 'auto')


def test_ac13_single_layer(tmp_path):
    """AC-13: the same with --layer lstm: one line, one entry."""
    proc, path = bench(tmp_path, ['--layer', 'lstm'])
    check_run(proc, path, ['lstm'], 'numpy', 'manual')


def test_ac13_truncate_applies_to_rnn(tmp_path):
    """AC-13 / 4.3: --truncate N is recorded for the RNN."""
    proc, path = bench(tmp_path, ['--layer', 'rnn', '--truncate', '3'])
    rows = check_run(proc, path, ['rnn'], 'numpy', 'manual')
    assert rows[0]['truncate'] == 3


def test_ac13_float64(tmp_path):
    """4.3: --floatx float64 is accepted and recorded."""
    path = tmp_path / 'f64.json'
    proc = common.run([sys.executable, '-W', 'error::RuntimeWarning', SCRIPT] + SMALL + ['--layer', 'gru', '--floatx', 'float64', '--json', str(path)])
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert entries(path)[0]['dtype'] == 'float64'


@pytest.mark.parametrize('args', [['--layer', 'nope'], ['--backend', 'cupy'], ['--diff', 'maybe'], ['--floatx', 'float16']])
def test_ac13_unknown_choice_exits_with_status_2(tmp_path, args):
    """AC-13: an unknown choice exits with status 2 (argparse), e.g. --layer nope."""
    proc = common.run([sys.executable, SCRIPT] + SMALL + args)
    assert os.path.exists(SCRIPT), 'benchmarks/rnn_batch.py does not exist'
    assert proc.returncode == 2, (proc.returncode, proc.stderr[-1500:])
    assert 'invalid choice' in proc.stderr, proc.stderr[-1500:]
