# -*- coding: utf-8 -*-
"""FEAT-016 AC-12: examples/text/seq2seq/seq2seq_transformer.py --min-digits N (1 <= N <= --digits, default --digits = off). Accepted and refused as specified (one
`error: ...` line and a non-zero exit for N below 1 or above --digits, before anything is trained; a value that is not a number is refused by the parser, non-zero
exit); --help lists it; with --min-digits equal to --digits (or not given) the output is that of the example without it; a tiny run with --min-digits 2 prints the
usual lines (the run line, one `epoch i/n: train loss/token ... | valid loss/token ... | valid exact match ...` line per epoch, the `source -> output (target)`
lines) with padded samples shown without their padding (digits only, sources of different lengths, no pad or end symbol), and writes no file."""

import os
import re
import sys

import pytest

import f16common as common

TINY = ['--samples', '200', '--embedding', '16', '--layers', '1', '--heads', '2', '--epochs', '2', '--batch-size', '32', '--digits', '4']
EPOCH = re.compile(r'^epoch (\d+)/(\d+): train loss/token \d+\.\d{4} \| valid loss/token \d+\.\d{4} \| valid exact match \d\.\d{4}$')
SHOW  = re.compile(r'^(\d+) -> (\d*) \((\d+)\)$')


def example(args, timeout = 900):
    return common.run([sys.executable, common.EXAMPLE] + list(args), cwd = common.EXAMPLE_DIR, timeout = timeout, extra_env = {'OMP_NUM_THREADS': '2'})


def listing():
    out = set()
    for top in (common.EXAMPLE_DIR, common.ROOT):
        out |= {os.path.join(top, n) for n in os.listdir(top) if n != '__pycache__' and n != '.work'}
    return out


def test_ac12_help_lists_min_digits_and_the_earlier_options():
    """AC-12: --help exits 0 and lists --min-digits together with the twelve earlier options."""
    res = example(['--help'])
    assert res.returncode == 0 and '--min-digits' in res.stdout
    for option in ('--task', '--digits', '--samples', '--embedding', '--layers', '--heads', '--epochs', '--batch-size', '--lr', '--positional', '--show', '--seed'):
        assert option in res.stdout, option


@pytest.mark.parametrize('args', [['--min-digits', '0'], ['--min-digits', '-3'], ['--min-digits', '5', '--digits', '4'], ['--min-digits', '7']])
def test_ac12_a_min_digits_outside_the_range_is_one_error_line_and_a_non_zero_exit(args):
    """AC-12 / section 9: a --min-digits below 1 or above --digits (the default 6 here) prints one line `error: ...` that names --min-digits, exits non-zero, and
    trains nothing (no epoch line)."""
    res = example(TINY + args if '--digits' not in args else TINY[:-2] + args)
    assert res.returncode != 0 and 'epoch' not in res.stdout
    lines = [l for l in (res.stdout + res.stderr).splitlines() if l.startswith('error:')]
    assert len(lines) == 1 and '--min-digits' in lines[0], res.stdout + res.stderr


def test_ac12_a_min_digits_that_is_not_a_number_is_refused_by_the_parser():
    """AC-12: --min-digits abc exits non-zero with a usage message and trains nothing."""
    res = example(TINY + ['--min-digits', 'abc'])
    assert res.returncode != 0 and 'epoch' not in res.stdout and '--min-digits' in res.stderr


def test_ac12_min_digits_equal_to_digits_is_the_example_without_it():
    """AC-12 / FR-08: `--min-digits 4 --digits 4` prints exactly what the same run without --min-digits prints (same seed): the option is off."""
    a = example(TINY + ['--show', '3'])
    b = example(TINY + ['--show', '3', '--min-digits', '4'])
    assert a.returncode == 0 and b.returncode == 0 and a.stdout == b.stdout


def test_ac12_a_tiny_run_with_padded_sources_prints_the_usual_lines_and_writes_no_file():
    """AC-12: with --min-digits 2 --digits 4: exit 0, a run line, two epoch lines in the usual format, the show lines `source -> output (target)` of digits only
    with sources of at least two different lengths between 2 and 4, no pad or end symbol in them, no traceback or warning on stderr, and the directory
    listings (the example's and the repository's) are unchanged."""
    before = listing()
    res = example(TINY + ['--min-digits', '2', '--show', '20'])
    assert res.returncode == 0, res.stderr[-1500:]
    assert listing() == before
    lines = res.stdout.strip().splitlines()
    assert lines[0].startswith('seq2seq transformer:') and 'parameters=' in lines[0]
    epochs = [l for l in lines if l.startswith('epoch')]
    assert len(epochs) == 2 and all(EPOCH.match(l) for l in epochs), epochs
    shown = [SHOW.match(l) for l in lines if '->' in l]
    assert len(shown) == 20 and all(shown), lines
    lengths = {len(m.group(1)) for m in shown}
    assert len(lengths) >= 2 and lengths <= {2, 3, 4}, lengths
    assert not [l for l in lines if re.search(r'pad|PAD|end|END', l)] and 'Traceback' not in res.stderr
