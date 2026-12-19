# -*- coding: utf-8 -*-
"""REFAC-004 acceptance tests: benchmark, carried suites, example, conv/pool suite, version, docs
(AC-25 .. AC-29)."""

import json
import os
import re
import subprocess
import sys

import pytest

import r4common as common

ROOT   = common.ROOT
BENCH  = os.path.join(ROOT, 'benchmarks', 'cnn_batch.py')
CARRIED = [os.path.join(common.HERE, 'carried_refac002'), os.path.join(common.HERE, 'carried_refac003')]


def run(args, cwd = ROOT, timeout = 1800, env_extra = None):
    env = dict(os.environ)
    env['PYTHONPATH'] = ROOT + os.pathsep + env.get('PYTHONPATH', '')
    env.update(env_extra or {})
    return subprocess.run(args, cwd = cwd, capture_output = True, text = True, timeout = timeout, env = env)


def bench(args, cwd):
    assert os.path.isfile(BENCH), 'benchmarks/cnn_batch.py does not exist'
    return run([sys.executable, '-W', 'error::RuntimeWarning', BENCH] + args, cwd = cwd, timeout = 900)


# ------------------------------------------------------------------ AC-25

@pytest.mark.slow
def test_ac25_benchmark_defaults_to_float32(tmp_path):
    """AC-25: --size 8 --repeats 2 --warmup 1 --json PATH exits 0 under -W error::RuntimeWarning and writes dtype float32."""
    out  = tmp_path / 'out.json'
    proc = bench(['--size', '8', '--repeats', '2', '--warmup', '1', '--json', str(out)], tmp_path)
    assert proc.returncode == 0, proc.stdout[-1500:] + proc.stderr[-2500:]
    data = json.loads(out.read_text())
    assert isinstance(data['numpy_version'], str) and isinstance(data['cpu_count'], int)
    assert len(data['results']) == 1
    e = data['results'][0]
    assert e['dtype'] == 'float32'
    assert e['model'] == 'cnn_8x8' and e['input_size'] == 8 and e['batch_size'] == 128 and e['optimizer'] == 'adam'
    assert e['repeats'] == 2 and e['warmup'] == 1 and len(e['times_ms']) == 2 and all(t > 0 for t in e['times_ms'])
    assert e['min_ms'] == pytest.approx(min(e['times_ms'])) and e['median_ms'] == pytest.approx(sum(e['times_ms']) / 2)


@pytest.mark.slow
def test_ac25_benchmark_floatx_float64_and_float32(tmp_path):
    """AC-25: --floatx float64 writes dtype float64; --floatx float32 writes float32."""
    for name in ('float64', 'float32'):
        out  = tmp_path / (name + '.json')
        proc = bench(['--size', '8', '--repeats', '2', '--warmup', '1', '--floatx', name, '--json', str(out)], tmp_path)
        assert proc.returncode == 0, proc.stdout[-1500:] + proc.stderr[-2500:]
        assert json.loads(out.read_text())['results'][0]['dtype'] == name


@pytest.mark.slow
def test_ac25_benchmark_rejects_float16(tmp_path):
    """AC-25: --floatx float16 exits 2 with a usage message and writes no JSON."""
    out  = tmp_path / 'out.json'
    proc = bench(['--size', '8', '--floatx', 'float16', '--json', str(out)], tmp_path)
    assert proc.returncode == 2, proc.stdout[-500:] + proc.stderr[-500:]
    assert 'usage' in proc.stderr.lower() and 'floatx' in proc.stderr
    assert not out.exists()


@pytest.mark.slow
@pytest.mark.parametrize('args', [['--size', '16'], ['--repeats', '0'], ['--batch-size', '0'], ['--warmup', '-1']])
def test_ac25_other_options_are_unchanged(args, tmp_path):
    """Section 4.6: the other options still reject invalid values with exit 2."""
    out  = tmp_path / 'out.json'
    proc = bench(args + ['--json', str(out)], tmp_path)
    assert proc.returncode == 2 and not out.exists()


def test_ac25_benchmark_script_seeds_through_the_backend():
    """AC-25: the script contains no np.random.seed and seeds with B.seed."""
    with open(BENCH, encoding = 'utf-8') as f:
        text = f.read()
    assert 'np.random.seed' not in text and 'numpy.random.seed' not in text
    assert re.search(r'\b(B|backend)\.seed\(', text), 'the script does not call B.seed'
    assert '--floatx' in text


# ------------------------------------------------------------------ AC-26 (the carried suites run as part of this directory)

def test_ac26_carried_suites_are_present_and_documented():
    """AC-26 guard: both carried folders hold test files and CARRIED.md lists the dropped and changed tests;
    the carried tests themselves run as part of this directory."""
    for folder in CARRIED:
        files = [f for f in os.listdir(folder) if f.startswith('test_') and f.endswith('.py')]
        assert len(files) >= 3, folder
    with open(os.path.join(common.HERE, 'CARRIED.md'), encoding = 'utf-8') as f:
        text = f.read()
    for token in ('S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8', 'S9'):
        assert token in text, token


# ------------------------------------------------------------------ AC-27

@pytest.mark.slow
def test_ac27_digits_cnn_example_reaches_97_percent():
    """AC-27: examples/digits/digits_cnn.py, run from its directory with MPLBACKEND=Agg, exits 0 and its printed
    Model Accuracy is at least 97.00%."""
    folder = os.path.join(ROOT, 'examples', 'digits')
    proc   = run([sys.executable, 'digits_cnn.py'], cwd = folder, timeout = 3000, env_extra = {'MPLBACKEND': 'Agg'})
    assert proc.returncode == 0, proc.stderr[-3000:]
    found = re.findall(r'Model Accuracy\s*:\s*([0-9.]+)%', proc.stdout)
    assert found, proc.stdout[-1500:]
    assert float(found[-1]) >= 97.00, found


# ------------------------------------------------------------------ AC-28

@pytest.mark.slow
def test_ac28_conv_pool_suite_passes():
    """AC-28: tests/test_conv_pool.py passes."""
    proc = run([sys.executable, '-m', 'pytest', 'tests/test_conv_pool.py', '-q', '-p', 'no:cacheprovider'])
    assert proc.returncode == 0, proc.stdout[-2500:]
    assert re.search(r'\b\d+ passed\b', proc.stdout) and 'failed' not in proc.stdout.splitlines()[-1], proc.stdout[-500:]


def test_ac28_version_is_2_0_0():
    """AC-28: the version is well formed (the string is the dotted VERSION, VERSION is three ints and the top-level ztlearn.__version__ agrees with the module's) and at least 2.0.0; the exact release is checked by REL-001."""
    import ztlearn
    from ztlearn.__version__ import VERSION, __version__ as version_string
    top = ztlearn.__version__
    if not isinstance(top, str):
        top = top.__version__
    assert top == version_string
    assert len(VERSION) == 3 and all(type(part) is int for part in VERSION)
    assert version_string == '.'.join(map(str, VERSION))
    assert tuple(VERSION) >= (2, 0, 0)


# ------------------------------------------------------------------ AC-29

def doc_text():
    with open(os.path.join(ROOT, 'docs', 'source', 'backend.rst'), encoding = 'utf-8') as f:
        return f.read()


def test_ac29_backend_page_describes_seed_and_float_type():
    """AC-29: docs/source/backend.rst contains seed, float32 and set_floatx."""
    text = doc_text()
    for needle in ('seed', 'float32', 'set_floatx'):
        assert needle in text, needle


def test_ac29_backend_page_lists_every_in_place_or_return_function():
    """AC-29: the page names every function in the in-place-or-return group of the backend's __all__."""
    text  = doc_text()
    group = common.inplace_group()
    assert {'iadd', 'isub', 'imul'} <= group
    missing = [n for n in sorted(group) if not re.search(r'(?<![A-Za-z0-9_]){}(?![A-Za-z0-9_])'.format(re.escape(n)), text)]
    assert not missing, missing


def test_ac29_backend_page_no_longer_says_the_default_is_float64():
    """AC-29: the page does not state that the default float type is float64."""
    text = doc_text()
    patterns = [r"default[\w ]{0,25}\bis\s+[`'\"]*float64", r"float64[`'\"]*\s+(is\s+)?(the\s+)?default",
                r"float64[`'\"]*\s+by\s+default", r"float64\s+zeros",
                r"floatx\(\)[`'\"]*\s+is\s+[`'\"]*float64[`'\"]*\s+unless"]
    hits = [p for p in patterns if re.search(p, text, re.I)]
    assert not hits, hits
