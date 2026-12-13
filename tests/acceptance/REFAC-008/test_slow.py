# -*- coding: utf-8 -*-
"""REFAC-008 AC-20 (numpy unchanged: suites as subprocesses), AC-21 (examples on torch) and AC-22 (benchmark option); all
run as subprocesses and are marked slow."""

import json
import os
import re
import sys

import pytest

import t8common as common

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

AUTO_SCRIPTS = ['digits/digits_cnn.py', 'digits/digits_mlp.py'] + sorted(
    'sequences/' + n for n in os.listdir(os.path.join(EXAMPLES, 'sequences')) if n.endswith('.py'))


def pytest_run(paths, extra_env = None):
    return common.run([sys.executable, '-m', 'pytest'] + paths + ['-q', '-p', 'no:cacheprovider'], extra_env = extra_env)


def assert_all_passed(proc):
    tail = proc.stdout[-2500:] + proc.stderr[-1000:]
    assert proc.returncode == 0, tail
    last = [l for l in proc.stdout.strip().splitlines() if re.search(r'\bin [0-9.]+s\b', l)][-1]
    assert re.search(r'\b\d+ passed\b', last), tail
    assert not re.search(r'\b(failed|errors?)\b', last), tail


# ------------------------------------------------------------------ AC-20

@pytest.mark.slow
@pytest.mark.parametrize('target', ['tests/unit', 'tests/regression', 'tests/test_conv_pool.py', 'tests/acceptance/REFAC-007'])
def test_ac20_numpy_suites_pass_in_the_default_configuration(target):
    """AC-20: tests/unit, tests/regression, tests/test_conv_pool.py and tests/acceptance/REFAC-007 (which runs REFAC-004 to
    REFAC-006) pass with numpy, in the default configuration."""
    assert_all_passed(pytest_run([target]))


# ------------------------------------------------------------------ AC-21

def run_example(script, extra_env):
    path = os.path.join(EXAMPLES, script)
    assert os.path.exists(path), script
    proc = common.run([sys.executable, os.path.basename(path)], cwd = os.path.dirname(path), timeout = 3000, extra_env = extra_env)
    assert proc.returncode == 0, '{}\n{}'.format(script, proc.stderr[-2500:])
    return proc


def assert_accuracy(proc, script):
    if script == 'digits/digits_cnn.py':
        found = re.findall(r'Model Accuracy\s*:\s*([0-9.]+)%', proc.stdout)
        assert found, proc.stdout[-1500:]
        assert float(found[-1]) >= 97.00, found


@pytest.mark.slow
@pytest.mark.parametrize('script', SCRIPTS)
def test_ac21_short_examples_run_on_torch(script):
    """AC-21: with ZTLEARN_BACKEND=torch each of the 20 short example scripts exits 0 (run from its directory, MPLBACKEND=Agg);
    digits_cnn.py prints a Model Accuracy of at least 97.00%."""
    assert len(SCRIPTS) == 20, SCRIPTS
    assert_accuracy(run_example(script, {'ZTLEARN_BACKEND': 'torch'}), script)


@pytest.mark.slow
@pytest.mark.parametrize('script', AUTO_SCRIPTS)
def test_ac21_examples_run_on_torch_in_auto_mode(script):
    """AC-21: with ZTLEARN_BACKEND=torch ZTLEARN_DIFF=auto, digits_cnn.py, digits_mlp.py and the three scripts under
    examples/sequences/ exit 0 and digits_cnn.py reaches at least 97.00%."""
    assert len(AUTO_SCRIPTS) == 5, AUTO_SCRIPTS
    assert_accuracy(run_example(script, {'ZTLEARN_BACKEND': 'torch', 'ZTLEARN_DIFF': 'auto'}), script)


# ------------------------------------------------------------------ AC-22

def bench(args):
    assert os.path.isfile(BENCH)
    return common.run([sys.executable, '-W', 'error::RuntimeWarning', BENCH] + args, timeout = 900)


def field(data, name):
    if name in data:
        return data[name]
    assert data['results'] and name in data['results'][0], 'no {} field in the JSON'.format(name)
    return data['results'][0][name]


@pytest.mark.slow
@pytest.mark.parametrize('extra, backend, diff', [([], 'numpy', 'manual'), (['--backend', 'numpy'], 'numpy', 'manual'),
                                                  (['--backend', 'torch'], 'torch', 'manual'),
                                                  (['--backend', 'torch', '--diff', 'manual'], 'torch', 'manual'),
                                                  (['--backend', 'torch', '--diff', 'auto'], 'torch', 'auto'),
                                                  (['--backend', 'numpy', '--diff', 'auto'], 'numpy', 'auto')])
def test_ac22_benchmark_writes_the_backend(tmp_path, extra, backend, diff):
    """AC-22: cnn_batch.py --size 8 --repeats 2 --warmup 1 --json writes backend numpy by default and torch with --backend torch,
    in each --diff mode, under -W error::RuntimeWarning."""
    out  = tmp_path / 'out.json'
    proc = bench(['--size', '8', '--repeats', '2', '--warmup', '1', '--json', str(out)] + extra)
    assert proc.returncode == 0, proc.stdout[-1500:] + proc.stderr[-2500:]
    data = json.loads(out.read_text())
    assert field(data, 'backend') == backend and field(data, 'diff') == diff
    assert len(data['results']) == 1 and len(data['results'][0]['times_ms']) == 2


@pytest.mark.slow
def test_ac22_benchmark_rejects_an_unknown_backend(tmp_path):
    """AC-22: --backend nope exits 2 with a usage message naming the choices and writes no JSON."""
    out  = tmp_path / 'out.json'
    proc = bench(['--size', '8', '--backend', 'nope', '--json', str(out)])
    assert proc.returncode == 2, proc.stdout[-500:] + proc.stderr[-500:]
    err = proc.stderr.lower()
    assert 'usage' in err and 'invalid choice' in err and 'numpy' in err and 'torch' in err
    assert not out.exists()
