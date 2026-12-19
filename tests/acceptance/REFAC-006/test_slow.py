# -*- coding: utf-8 -*-
"""REFAC-006 AC-23 to AC-26: suites, examples and benchmark run as subprocesses (marked slow)."""

import json
import os
import re
import sys

import pytest

import a6common as common

EXAMPLES = os.path.join(common.ROOT, 'examples')
BENCH    = os.path.join(common.ROOT, 'benchmarks', 'cnn_batch.py')

SCRIPTS = (['digits/digits_cnn.py', 'digits/digits_mlp.py', 'digits/digits_perceptron.py', 'digits/digits_pca.py'] +
           ['iris/iris_kmeans_clustering.py', 'iris/iris_logistic_regression.py', 'iris/iris_mlp.py',
            'iris/iris_pca.py', 'iris/iris_perceptron.py'] +
           ['boston/boston_elastic_regression.py', 'boston/boston_linear_regression.py',
            'boston/boston_polynomial_regression.py'] +
           ['pima_indians/pima_indians_kmeans_clustering.py', 'pima_indians/pima_indians_logistic_regression.py',
            'pima_indians/pima_indians_pca.py'] +
           ['optimizations/optimization.py', 'optimizations/opt_viz.py'] +
           sorted('sequences/' + n for n in os.listdir(os.path.join(EXAMPLES, 'sequences')) if n.endswith('.py')))


def pytest_run(paths, extra_env = None):
    return common.run([sys.executable, '-m', 'pytest'] + paths + ['-q', '-p', 'no:cacheprovider'], extra_env = extra_env)


def assert_all_passed(proc):
    tail = proc.stdout[-2500:] + proc.stderr[-1000:]
    assert proc.returncode == 0, tail
    last = [l for l in proc.stdout.strip().splitlines() if re.search(r'\bin [0-9.]+s\b', l)][-1]
    assert re.search(r'\b\d+ passed\b', last), tail
    assert not re.search(r'\b(failed|errors?)\b', last), tail


def assert_env_is_auto():
    proc = common.run_code("from ztlearn import backend as B; print('MODE=' + B.get_differentiation())",
                           extra_env = {'ZTLEARN_DIFF': 'auto'})
    assert proc.returncode == 0 and 'MODE=auto' in proc.stdout, proc.stderr[-1500:]


# ------------------------------------------------------------------ AC-23

def test_ac23_version_is_unchanged():
    """AC-23: the version is well formed (the string is the dotted VERSION, VERSION is three ints) and at least 2.0.0; the exact release is checked by REL-001."""
    # ztlearn.__version__ is the submodule ztlearn/__version__.py (as REFAC-004 reads it)
    from ztlearn.__version__ import VERSION, __version__ as version_string
    assert len(VERSION) == 3 and all(type(part) is int for part in VERSION)
    assert version_string == '.'.join(map(str, VERSION))
    assert tuple(VERSION) >= (2, 0, 0)


@pytest.mark.slow
@pytest.mark.parametrize('target', ['tests/unit', 'tests/test_conv_pool.py', 'tests/acceptance/REFAC-004',
                                    'tests/acceptance/REFAC-005'])
def test_ac23_default_mode_suites_pass(target):
    """AC-23: in the default mode the unit suite, the conv/pool suite and the REFAC-004 and REFAC-005 acceptance
    suites pass."""
    assert_all_passed(pytest_run([target]))


# ------------------------------------------------------------------ AC-24

@pytest.mark.slow
@pytest.mark.parametrize('target', ['tests/unit', 'tests/test_conv_pool.py', 'tests/acceptance/REFAC-005'])
def test_ac24_suites_pass_with_ztlearn_diff_auto(target):
    """AC-24: with ZTLEARN_DIFF=auto in the environment the unit suite, the conv/pool suite and the REFAC-005
    acceptance suite pass."""
    assert_env_is_auto()
    assert_all_passed(pytest_run([target], extra_env = {'ZTLEARN_DIFF': 'auto'}))


# ------------------------------------------------------------------ AC-25

@pytest.mark.slow
@pytest.mark.parametrize('script', SCRIPTS)
def test_ac25_short_examples_run_in_auto_mode(script):
    """AC-25: each of the 20 short example scripts exits 0 with ZTLEARN_DIFF=auto (run from its directory, MPLBACKEND=Agg);
    digits_cnn.py prints a Model Accuracy of at least 97.00%."""
    assert len(SCRIPTS) == 20, SCRIPTS
    assert_env_is_auto()
    path = os.path.join(EXAMPLES, script)
    assert os.path.exists(path), script
    proc = common.run([sys.executable, os.path.basename(path)], cwd = os.path.dirname(path), timeout = 3000,
                      extra_env = {'ZTLEARN_DIFF': 'auto'})
    assert proc.returncode == 0, '{}\n{}'.format(script, proc.stderr[-2500:])
    if script == 'digits/digits_cnn.py':
        found = re.findall(r'Model Accuracy\s*:\s*([0-9.]+)%', proc.stdout)
        assert found, proc.stdout[-1500:]
        assert float(found[-1]) >= 97.00, found


# ------------------------------------------------------------------ AC-26

def bench(args):
    assert os.path.isfile(BENCH)
    return common.run([sys.executable, '-W', 'error::RuntimeWarning', BENCH] + args, timeout = 900)


def diff_field(data):
    if 'diff' in data:
        return data['diff']
    assert data['results'] and 'diff' in data['results'][0], 'no diff field in the JSON'
    return data['results'][0]['diff']


@pytest.mark.slow
@pytest.mark.parametrize('extra, expected', [([], 'manual'), (['--diff', 'manual'], 'manual'), (['--diff', 'auto'], 'auto')])
def test_ac26_benchmark_writes_the_mode(tmp_path, extra, expected):
    """AC-26: the benchmark writes a diff field: manual by default and with --diff manual, auto with --diff auto, under
    -W error::RuntimeWarning."""
    out  = tmp_path / 'out.json'
    proc = bench(['--size', '8', '--repeats', '2', '--warmup', '1', '--json', str(out)] + extra)
    assert proc.returncode == 0, proc.stdout[-1500:] + proc.stderr[-2500:]
    data = json.loads(out.read_text())
    assert diff_field(data) == expected
    assert len(data['results']) == 1 and len(data['results'][0]['times_ms']) == 2


@pytest.mark.slow
def test_ac26_benchmark_rejects_an_unknown_mode(tmp_path):
    """AC-26: --diff nope exits 2 with a usage message naming the choices and writes no JSON."""
    out  = tmp_path / 'out.json'
    proc = bench(['--size', '8', '--diff', 'nope', '--json', str(out)])
    assert proc.returncode == 2, proc.stdout[-500:] + proc.stderr[-500:]
    err = proc.stderr.lower()
    assert 'usage' in err and 'invalid choice' in err and 'manual' in err and 'auto' in err
    assert not out.exists()
