# -*- coding: utf-8 -*-
"""FEAT-013 AC-10: benchmarks/gpt_generate.py (spec section 4), run as a subprocess with small sizes under -W error::RuntimeWarning. It must exit 0
on both backends, print the two times, their ratio and that the tokens are equal, accept the options of section 4, write the --json file with those
numbers, import numpy only (no torch import) as the existing benchmarks do, and exit non-zero when the two token arrays differ (the output
then has the line 'tokens equal: False').

What these tests require of the output (the wording beyond this is the implementer's):
  stdout   : a line that contains the word 'ratio' and a decimal number (case does not matter); a line that contains 'tokens equal' and the word
             True; at least two other lines that each contain the word 'cache' and a decimal number (the time without and the time with the
             cache, for example 'without cache: 12.3 ms' and 'with cache: 4.1 ms').
  --json   : a JSON object (nested objects and lists allowed); somewhere in it a key containing 'ratio' with a positive number, a key containing
             'equal' with the value true, and at least two keys whose name contains 'ms', 'time' or 'sec' with positive numbers (the two best
             times).
No assertion is made on the size of a time or of the ratio (speed is V-01, a manual criterion)."""

import ast
import json
import os
import re
import sys

import pytest

import f13common as common

SCRIPT = os.path.join(common.ROOT, 'benchmarks', 'gpt_generate.py')
SMALL  = ['--length', '12', '--embedding', '8', '--layers', '1', '--heads', '2', '--prompt', '3', '--new', '6', '--repeats', '2']
NUMBER = r'[0-9]+(?:\.[0-9]+)?(?:e[-+]?[0-9]+)?'


def bench(tmp_path, extra = (), json_name = 'out.json', small = SMALL, with_json = True, warn = True):
    path = tmp_path / json_name
    cmd  = [sys.executable] + (['-W', 'error::RuntimeWarning'] if warn else []) + [SCRIPT] + list(small) + list(extra)
    if with_json:
        cmd += ['--json', str(path)]
    proc = common.run(cmd, timeout = 900, extra_env = common.THREAD_ENV)
    return proc, path


def walk(value, key = ''):
    """ (key, value) of every entry of a JSON value, nested objects and lists included """
    if isinstance(value, dict):
        for k, v in value.items():
            yield (str(k), v)
            yield from walk(v, str(k))
    elif isinstance(value, list):
        for v in value:
            yield from walk(v, key)


def numbers_under(data, words):
    return [v for k, v in walk(data) if any(w in k.lower() for w in words) and isinstance(v, (int, float)) and not isinstance(v, bool)]


def check_output(proc, path, with_json = True):
    assert proc.returncode == 0, proc.stdout[-1500:] + proc.stderr[-2500:]
    lines = [l for l in proc.stdout.splitlines() if l.strip()]
    ratio = [l for l in lines if re.search(r'ratio', l, re.I) and re.search(NUMBER, l)]
    equal = [l for l in lines if re.search(r'tokens\s+equal', l, re.I) and re.search(r'\bTrue\b', l)]
    times = [l for l in lines if re.search(r'cache', l, re.I) and re.search(NUMBER, l) and l not in ratio and l not in equal]
    assert len(ratio) >= 1, ('no line with ratio and a number', lines)
    assert len(equal) >= 1, ('no line "tokens equal: True"', lines)
    assert len(times) >= 2, ('fewer than two lines with the word cache and a number (the two times)', lines)
    assert not [l for l in lines if re.search(r'tokens\s+equal', l, re.I) and re.search(r'\bFalse\b', l)]
    if not with_json:
        return None
    with open(path) as f:
        data = json.load(f)
    assert isinstance(data, dict)
    assert any(v > 0 for v in numbers_under(data, ['ratio'])), data
    assert [v for k, v in walk(data) if 'equal' in k.lower() and v is True], data
    positive = [v for v in numbers_under(data, ['ms', 'time', 'sec']) if v > 0]
    assert len(positive) >= 2, data
    return data


def test_ac10_the_script_exists_and_is_python():
    """AC-10: benchmarks/gpt_generate.py exists and parses."""
    assert os.path.isfile(SCRIPT), 'benchmarks/gpt_generate.py does not exist'
    ast.parse(common.read(SCRIPT))


def test_ac10_numpy_run_prints_two_times_a_ratio_and_equal_tokens_and_writes_json(tmp_path):
    """AC-10: with small sizes on the default backend the script exits 0 under -W error::RuntimeWarning, prints two time lines, a ratio
    line and 'tokens equal: True', and writes the JSON file with the ratio, the equality and two times."""
    proc, path = bench(tmp_path)
    check_output(proc, path)


def test_ac10_torch_backend(tmp_path):
    """AC-10: the same with --backend torch."""
    proc, path = bench(tmp_path, ['--backend', 'torch'])
    check_output(proc, path)


@pytest.mark.parametrize('positional', ['learned', 'sinusoidal', 'rotary'])
def test_ac10_every_positional_value_gives_equal_tokens(tmp_path, positional):
    """AC-10: --positional learned, sinusoidal and rotary are accepted and the reported tokens are equal (the cached and uncached runs
    give the same array)."""
    proc, path = bench(tmp_path, ['--positional', positional])
    check_output(proc, path)


@pytest.mark.parametrize('floatx', ['float32', 'float64'])
def test_ac10_floatx_option(tmp_path, floatx):
    """AC-10: --floatx float32 and float64 are accepted. In float64 the run exits 0 with equal tokens. In float32 a token can differ only
    where two candidates are closer than 1e-4 (spec section 3), so a non-zero exit is accepted there only when the script says so: the
    output then has a 'tokens equal' line with False."""
    proc, path = bench(tmp_path, ['--floatx', floatx])
    if floatx == 'float32' and proc.returncode != 0:
        assert re.search(r'tokens\s+equal\W+False', proc.stdout, re.I), proc.stdout[-1500:] + proc.stderr[-1500:]
        return
    check_output(proc, path)


def test_ac10_a_run_that_crosses_the_length(tmp_path):
    """AC-10: with --new larger than length - prompt (here length 8, prompt 3, new 9: the window slides for the last steps) the run exits 0
    and the tokens are equal."""
    proc, path = bench(tmp_path, small = ['--length', '8', '--embedding', '8', '--layers', '1', '--heads', '2', '--prompt', '3', '--new', '9', '--repeats', '2'])
    check_output(proc, path)


def test_ac10_the_defaults_for_new_and_repeats_are_accepted(tmp_path):
    """AC-10 / section 4: without --new (default length - prompt) and without --repeats (default 3) the run exits 0 with small other
    sizes and prints equal tokens."""
    proc, path = bench(tmp_path, small = ['--length', '10', '--embedding', '8', '--layers', '1', '--heads', '2', '--prompt', '4'])
    check_output(proc, path)


def test_ac10_runs_without_json(tmp_path):
    """AC-10: --json is optional: without it the run exits 0, prints the lines and writes no file in the working directory."""
    before = set(os.listdir(common.ROOT))
    proc, path = bench(tmp_path, with_json = False)
    check_output(proc, path, with_json = False)
    assert not path.exists() and set(os.listdir(common.ROOT)) == before


def test_ac10_help_lists_the_options():
    """AC-10 / section 4: --help exits 0 and names every option of the section."""
    proc = common.run([sys.executable, SCRIPT, '--help'], timeout = 300)
    assert proc.returncode == 0, proc.stderr[-1500:]
    for option in ['--backend', '--floatx', '--length', '--embedding', '--layers', '--heads', '--positional', '--prompt', '--new', '--repeats', '--json']:
        assert option in proc.stdout, option


@pytest.mark.parametrize('args', [['--backend', 'cupy'], ['--floatx', 'float16'], ['--positional', 'nope']])
def test_ac10_an_unknown_choice_exits_with_status_2(args):
    """AC-10: an unknown choice for --backend, --floatx or --positional exits with status 2 (argparse) and says invalid choice."""
    assert os.path.exists(SCRIPT), 'benchmarks/gpt_generate.py does not exist'
    proc = common.run([sys.executable, SCRIPT] + SMALL + args, timeout = 300)
    assert proc.returncode == 2, (proc.returncode, proc.stderr[-1500:])
    assert 'invalid choice' in proc.stderr, proc.stderr[-1500:]


def test_ac10_the_script_imports_numpy_and_the_library_only():
    """AC-10: the script imports no torch (it imports numpy only, as cnn_batch.py and rnn_batch.py do: the backend is chosen with the
    library), and no module other than the standard library, numpy and ztlearn."""
    tree = ast.parse(common.read(SCRIPT))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {a.name.split('.')[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            modules.add((node.module or '').split('.')[0])
    assert 'torch' not in modules
    assert modules <= common.STDLIB | {'numpy', 'ztlearn'}, modules
    text = common.read(SCRIPT)
    assert 'import_module' not in text and '__import__' not in text


def test_ac10_the_script_generates_with_and_without_the_cache():
    """AC-10: the script calls generate (an attribute call named generate) with use_cache (the keyword, or the fifth argument) and names
    max_length through the --length option."""
    text = common.read(SCRIPT)
    assert re.search(r'\.generate\(', text) and 'use_cache' in text and '--length' in text


def test_ac10_the_script_exits_non_zero_when_the_two_token_arrays_differ(tmp_path):
    """AC-10 / section 4: with GPT.generate patched in the child process so that the run with use_cache = True returns other tokens, the
    script exits non-zero and does not print 'tokens equal: True'. The patch is applied by a small wrapper that then runs the script itself
    (runpy), so the script is the real one."""
    wrapper = (
        "import runpy, sys\n"
        "from ztlearn.dl.models import GPT\n"
        "original = GPT.generate\n"
        "def broken(self, *args, **kwargs):\n"
        "    out = original(self, *args, **kwargs)\n"
        "    cached = kwargs.get('use_cache', args[4] if len(args) > 4 else False)\n"
        "    if cached:\n"
        "        out = out.copy()\n"
        "        out[..., -1] = (out[..., -1] + 1) % self.vocab_size\n"
        "    return out\n"
        "GPT.generate = broken\n"
        "script = sys.argv[1]\n"
        "sys.argv = sys.argv[1:]\n"
        "runpy.run_path(script, run_name = '__main__')\n")
    assert os.path.isfile(SCRIPT), 'benchmarks/gpt_generate.py does not exist'
    path = tmp_path / 'out.json'
    proc = common.run([sys.executable, '-c', wrapper, SCRIPT] + SMALL + ['--json', str(path)], timeout = 900, extra_env = common.THREAD_ENV)
    assert proc.returncode != 0, proc.stdout[-1500:]
    assert re.search(r'tokens\s+equal\W+False', proc.stdout, re.I), proc.stdout
    assert not re.search(r'tokens\s+equal\W+True', proc.stdout, re.I), proc.stdout
