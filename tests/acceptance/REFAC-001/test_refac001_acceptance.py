# -*- coding: utf-8 -*-
"""Acceptance tests for REFAC-001 (backend refactor phase 1: safety net).

The unit suite under tests/unit is treated as the product. Expected values come from
docs/specifications/REFAC-001.md.
"""

import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
import time

from pathlib import Path

import numpy as np
import pytest

HERE     = Path(__file__).resolve().parent
ROOT     = HERE.parents[2]
UNIT_DIR = ROOT / 'tests' / 'unit'
PYTHON   = sys.executable
BENCH    = ROOT / 'benchmarks' / 'cnn_batch.py'
LINE_RE  = re.compile(r'^(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\s+(\S+)(?:\s+-\s+(.*))?$')


def run(args, cwd = ROOT, plugin = None, timeout = 900):
    env = dict(os.environ)
    if plugin is not None:
        env['PYTHONPATH'] = str(HERE) + os.pathsep + env.get('PYTHONPATH', '')
    t0   = time.time()
    proc = subprocess.run(args, cwd = str(cwd), env = env, capture_output = True,
                          text = True, timeout = timeout)
    proc.elapsed = time.time() - t0
    return proc


def pytest_run(targets, extra = (), plugin = None):
    cmd = [PYTHON, '-m', 'pytest'] + list(targets) + list(extra)
    if plugin is not None:
        cmd += ['-p', plugin]
    return run(cmd, plugin = plugin)


def parse_results(stdout):
    results = {}
    for line in stdout.splitlines():
        m = LINE_RE.match(line.strip())
        if m:
            results[m.group(2)] = (m.group(1), m.group(3))
    return results


def find(results, suffix):
    return [(k, v) for k, v in results.items() if k.endswith(suffix)]


# ---------------------------------------------------------------- gradcheck loading

def load_gradcheck():
    path = UNIT_DIR / 'gradcheck.py'
    assert path.exists(), 'tests/unit/gradcheck.py does not exist yet'
    spec = importlib.util.spec_from_file_location('gradcheck_under_test', str(path))
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope = 'module')
def gc():
    return load_gradcheck()


# ---------------------------------------------------------------- shared subprocess runs

@pytest.fixture(scope = 'module')
def collected():
    return pytest_run(['--collect-only', '-q', 'tests/unit'])


@pytest.fixture(scope = 'module')
def collected_ids(collected):
    return [l.strip() for l in collected.stdout.splitlines() if '::' in l]


@pytest.fixture(scope = 'module')
def unit_run():
    proc         = pytest_run(['tests/unit', '-q', '-rA'])
    proc.results = parse_results(proc.stdout)
    return proc


def has_id(ids, file_name, func, param = None):
    suffix = '{}::{}'.format(file_name, func) + ('[{}]'.format(param) if param is not None else '')
    return any(i.endswith(suffix) for i in ids)


# ================================================================ AC-01

SHAPES = [(3,), (2, 3), (2, 2, 2, 3)]


@pytest.mark.parametrize('shape', SHAPES)
def test_ac01_numerical_gradient_quadratic(gc, shape):
    """AC-01: gradient of sum(x ** 2) is 2x, x unchanged."""
    rng      = np.random.RandomState(0)
    x        = rng.randn(*shape)
    original = x.copy()
    g        = gc.numerical_gradient(lambda: np.sum(x ** 2), x)
    assert g.shape == x.shape
    assert g.dtype == np.float64
    assert np.max(np.abs(g - 2 * original)) <= 1e-7
    assert x.tobytes() == original.tobytes()


@pytest.mark.parametrize('shape', SHAPES)
def test_ac01_numerical_gradient_sin(gc, shape):
    """AC-01: gradient of sum(sin(x)) is cos(x)."""
    rng      = np.random.RandomState(1)
    x        = rng.randn(*shape)
    original = x.copy()
    g        = gc.numerical_gradient(lambda: np.sum(np.sin(x)), x)
    assert g.shape == x.shape
    assert np.max(np.abs(g - np.cos(original))) <= 1e-7
    assert x.tobytes() == original.tobytes()


@pytest.mark.parametrize('shape', SHAPES)
def test_ac01_numerical_gradient_linear(gc, shape):
    """AC-01: gradient of sum(A * x) is A."""
    rng      = np.random.RandomState(2)
    x        = rng.randn(*shape)
    A        = rng.randn(*shape)
    original = x.copy()
    g        = gc.numerical_gradient(lambda: np.sum(A * x), x)
    assert g.shape == x.shape
    assert np.max(np.abs(g - A)) <= 1e-7
    assert x.tobytes() == original.tobytes()


def test_ac01_numerical_gradient_custom_eps(gc):
    """AC-01: eps is a parameter."""
    x = np.array([0.5, -1.5, 2.0])
    g = gc.numerical_gradient(lambda: np.sum(x ** 2), x, eps = 1e-4)
    assert np.max(np.abs(g - 2 * x)) <= 1e-7


@pytest.mark.parametrize('dtype', [np.float32, np.int64, np.int32])
def test_ac01_numerical_gradient_rejects_wrong_dtype(gc, dtype):
    """AC-01: float32 or integer x raises TypeError."""
    x = np.array([1, 2, 3], dtype = dtype)
    with pytest.raises(TypeError):
        gc.numerical_gradient(lambda: float(np.sum(x)), x)


def test_ac01_numerical_gradient_rejects_non_array(gc):
    """AC-01: x that is not a numpy array raises TypeError."""
    x = [1.0, 2.0]
    with pytest.raises(TypeError):
        gc.numerical_gradient(lambda: float(sum(x)), x)


def test_ac01_gradcheck_imports_only_numpy_and_stdlib():
    """AC-01 / section 4.1: module imports only numpy and the standard library."""
    path = UNIT_DIR / 'gradcheck.py'
    assert path.exists(), 'tests/unit/gradcheck.py does not exist yet'
    tree = ast.parse(path.read_text())
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name.split('.')[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, 'relative import in gradcheck.py'
            mods.add((node.module or '').split('.')[0])
    allowed = set(sys.stdlib_module_names) | {'numpy'}
    assert mods <= allowed, 'unexpected imports: {}'.format(mods - allowed)


# ================================================================ AC-02

def test_ac02_equal_arrays_pass(gc):
    """AC-02: identical arrays return without error."""
    a = np.arange(6, dtype = np.float64).reshape(2, 3)
    gc.assert_gradients_close(a, a.copy())


def test_ac02_difference_at_atol_passes(gc):
    """AC-02: max abs difference exactly atol passes."""
    gc.assert_gradients_close(np.array([0.0, 1.0]), np.array([0.5e-5, 1.0]), atol = 0.5e-5)


def test_ac02_default_atol_is_1e_minus_5(gc):
    """AC-02: default atol is 1e-5."""
    gc.assert_gradients_close(np.array([1.0]), np.array([1.0 + 5e-6]))
    with pytest.raises(AssertionError):
        gc.assert_gradients_close(np.array([1.0]), np.array([1.0 + 2e-5]))


def test_ac02_relative_scale_error_raises(gc):
    """AC-02: a 1% error on entries of magnitude 1 raises."""
    g = np.array([1.0, -1.0, 1.0])
    with pytest.raises(AssertionError):
        gc.assert_gradients_close(g, g * 1.01)


def test_ac02_custom_atol(gc):
    """AC-02: atol is honoured in both directions."""
    a = np.array([0.0])
    b = np.array([0.01])
    gc.assert_gradients_close(a, b, atol = 0.1)
    with pytest.raises(AssertionError):
        gc.assert_gradients_close(a, b, atol = 1e-3)


def test_ac02_shape_mismatch_raises(gc):
    """AC-02: different shapes raise AssertionError even if broadcastable."""
    with pytest.raises(AssertionError):
        gc.assert_gradients_close(np.zeros((1, 3)), np.zeros((3,)))
    with pytest.raises(AssertionError):
        gc.assert_gradients_close(np.zeros((2, 3)), np.zeros((3, 2)))


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
def test_ac02_nan_or_inf_raises(gc, bad):
    """AC-02: NaN or infinity in either array raises."""
    good    = np.zeros(3)
    withbad = np.array([0.0, bad, 0.0])
    with pytest.raises(AssertionError):
        gc.assert_gradients_close(withbad, good)
    with pytest.raises(AssertionError):
        gc.assert_gradients_close(good, withbad)
    with pytest.raises(AssertionError):
        gc.assert_gradients_close(withbad, withbad)


def test_ac02_message_includes_max_difference(gc):
    """AC-02: the message includes the maximum absolute difference."""
    with pytest.raises(AssertionError) as info:
        gc.assert_gradients_close(np.array([0.0, 0.0]), np.array([0.25, 0.5]))
    nums = [float(t) for t in re.findall(r'\d+\.?\d*(?:[eE][-+]?\d+)?', str(info.value))]
    assert any(abs(n - 0.5) < 1e-6 for n in nums), str(info.value)


# ================================================================ AC-03 .. AC-07 (collection)

LAYER_IDS = ['Activation', 'Dense', 'Dropout', 'Flatten', 'Reshape', 'UpSampling2D',
             'MaxPooling2D', 'AveragePool2D', 'Conv2D', 'ConvLoop2D', 'BatchNormalization',
             'LayerNormalization1D', 'RNN', 'GRU', 'LSTM']


def test_ac03_collection_exits_zero(collected):
    """AC-03: pytest tests/unit --collect-only -q exits 0."""
    assert collected.returncode == 0, collected.stdout[-2000:] + collected.stderr[-2000:]


@pytest.mark.parametrize('layer', LAYER_IDS)
def test_ac03_input_gradient_collected(collected, collected_ids, layer):
    """AC-03: test_input_gradient[<layer>] is collected."""
    assert collected.returncode == 0
    assert has_id(collected_ids, 'test_layer_gradients.py', 'test_input_gradient', layer)


@pytest.mark.parametrize('pid', ['Dense-weights', 'Dense-bias', 'Conv2D-weights', 'Conv2D-bias'])
def test_ac04_exact_parameter_ids(collected, collected_ids, pid):
    """AC-04: required exact parameter-gradient IDs are collected."""
    assert collected.returncode == 0
    assert has_id(collected_ids, 'test_layer_gradients.py', 'test_parameter_gradient', pid)


@pytest.mark.parametrize('prefix', ['ConvLoop2D-', 'Embedding-', 'BatchNormalization-',
                                    'LayerNormalization1D-', 'RNN-', 'GRU-', 'LSTM-'])
def test_ac04_parameter_id_prefixes(collected, collected_ids, prefix):
    """AC-04: at least one parameter-gradient ID per required prefix."""
    assert collected.returncode == 0
    needle = 'test_layer_gradients.py::test_parameter_gradient[' + prefix
    assert any(needle in i for i in collected_ids)


def test_ac05_activation_ids(collected, collected_ids):
    """AC-05: one test_derivative per registered activation."""
    from ztlearn.activations import ActivationFunction
    assert collected.returncode == 0
    keys = list(ActivationFunction._functions.keys())
    assert len(keys) >= 11
    missing = [k for k in keys if not has_id(collected_ids, 'test_activation_gradients.py', 'test_derivative', k)]
    assert not missing, missing


def test_ac05_objective_ids(collected, collected_ids):
    """AC-05: one test_derivative per distinct objective class."""
    from ztlearn.objectives import ObjectiveFunction
    assert collected.returncode == 0
    names = sorted({cls.__name__ for cls in ObjectiveFunction._functions.values()})
    assert len(names) == 7
    missing = [n for n in names if not has_id(collected_ids, 'test_objective_gradients.py', 'test_derivative', n)]
    assert not missing, missing


def test_ac06_optimizer_ids(collected, collected_ids):
    """AC-06: one test_three_steps per registered optimizer."""
    from ztlearn.optimizers import OptimizationFunction
    assert collected.returncode == 0
    keys = list(OptimizationFunction._optimizers.keys())
    assert len(keys) >= 8
    missing = [k for k in keys if not has_id(collected_ids, 'test_optimizer_steps.py', 'test_three_steps', k)]
    assert not missing, missing


BUG_FUNCS = ['test_bug_optimizer_state_lost', 'test_bug_sgd_momentum_kwarg_ignored',
             'test_bug_conv2d_input_shape_overwritten', 'test_bug_batchnorm_per_pixel_parameters',
             'test_bug_backward_uses_updated_weights', 'test_bug_dropout_inference_scaling',
             'test_bug_upsampling2d_backward_drops_gradient', 'test_bug_initializer_discards_seed']


@pytest.mark.parametrize('func', BUG_FUNCS)
def test_ac07_known_bug_collected(collected, collected_ids, func):
    """AC-07: each known-bug test function is collected."""
    assert collected.returncode == 0
    assert has_id(collected_ids, 'test_known_bugs.py', func)


# ================================================================ AC-08

def test_ac08_exit_zero_and_counts(unit_run):
    """AC-08: unit suite exits 0, none failed/errored/skipped/xpassed, at least one passed."""
    out = unit_run.stdout
    assert unit_run.returncode == 0, out[-3000:]
    summary = out.strip().splitlines()[-1]
    counts  = {m.group(2): int(m.group(1)) for m in re.finditer(r'(\d+) (failed|passed|skipped|xfailed|xpassed|errors?|deselected)', summary)}
    assert counts.get('passed', 0) >= 1, summary
    for bad in ('failed', 'skipped', 'xpassed', 'error', 'errors'):
        assert counts.get(bad, 0) == 0, summary
    statuses = {v[0] for v in unit_run.results.values()}
    assert not statuses & {'FAILED', 'ERROR', 'SKIPPED', 'XPASS'}, statuses
    assert 'PASSED' in statuses


@pytest.mark.parametrize('func', ['test_bug_optimizer_state_lost',
                                  'test_bug_sgd_momentum_kwarg_ignored',
                                  'test_bug_conv2d_input_shape_overwritten'])
def test_ac08_run_bugs_are_xfail(unit_run, func):
    """AC-08: the three reproduced ("Run") bugs are reported XFAIL."""
    hits = find(unit_run.results, 'test_known_bugs.py::' + func)
    assert hits, 'not reported at all'
    assert hits[0][1][0] == 'XFAIL', hits


def test_ac08_xfail_reasons_tagged(unit_run):
    """AC-08: every XFAIL reason starts with KNOWN-BUG: or UNLISTED:."""
    xf = {k: v for k, v in unit_run.results.items() if v[0] == 'XFAIL'}
    assert xf, 'no XFAIL reported'
    bad = {k: v[1] for k, v in xf.items() if not (v[1] or '').startswith(('KNOWN-BUG:', 'UNLISTED:'))}
    assert not bad, bad


# ================================================================ AC-09 .. AC-12 (sabotage)

def run_sabotaged(target, plugin):
    proc         = pytest_run([target, '-q', '-rA'], plugin = plugin)
    proc.results = parse_results(proc.stdout)
    return proc


def test_ac09_dense_input_gradient_sabotage_detected():
    """AC-09: a 1% error in Dense input gradient fails test_input_gradient[Dense]."""
    proc = run_sabotaged('tests/unit/test_layer_gradients.py', 'sabotage_dense_input')
    hits = find(proc.results, 'test_input_gradient[Dense]')
    assert hits, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert hits[0][1][0] == 'FAILED', hits


def test_ac09_dense_weight_gradient_sabotage_detected():
    """AC-09: a 1% error in Dense weight gradient fails test_parameter_gradient[Dense-weights]."""
    proc = run_sabotaged('tests/unit/test_layer_gradients.py', 'sabotage_dense_weight')
    hits = find(proc.results, 'test_parameter_gradient[Dense-weights]')
    assert hits, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert hits[0][1][0] == 'FAILED', hits


def test_ac10_tanh_derivative_sabotage_detected():
    """AC-10: a 1% error in TanH.derivative fails test_derivative[tanh]."""
    proc = run_sabotaged('tests/unit/test_activation_gradients.py', 'sabotage_tanh')
    hits = find(proc.results, 'test_derivative[tanh]')
    assert hits, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert hits[0][1][0] == 'FAILED', hits


def test_ac11_mse_derivative_sabotage_detected():
    """AC-11: a 1% error in MeanSquaredError.derivative fails test_derivative[MeanSquaredError]."""
    proc = run_sabotaged('tests/unit/test_objective_gradients.py', 'sabotage_mse')
    hits = find(proc.results, 'test_derivative[MeanSquaredError]')
    assert hits, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert hits[0][1][0] == 'FAILED', hits


def test_ac12_sgd_double_lr_sabotage_detected():
    """AC-12: SGD applying twice the learning rate fails test_three_steps[sgd]."""
    proc = run_sabotaged('tests/unit/test_optimizer_steps.py', 'sabotage_sgd')
    hits = find(proc.results, 'test_three_steps[sgd]')
    assert hits, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert hits[0][1][0] == 'FAILED', hits


def test_ac12_sgd_passes_without_sabotage():
    """AC-12: without a plugin test_three_steps[sgd] is PASSED."""
    proc = run_sabotaged('tests/unit/test_optimizer_steps.py', None)
    hits = find(proc.results, 'test_three_steps[sgd]')
    assert hits, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert hits[0][1][0] == 'PASSED', hits


# ================================================================ AC-13 / AC-19 (benchmark)

def bench(args, cwd):
    assert BENCH.exists(), 'benchmarks/cnn_batch.py does not exist yet'
    return run([PYTHON, str(BENCH)] + args, cwd = cwd)


def check_result_shape(entry, size, repeats, warmup):
    assert entry['model'] == 'cnn_{0}x{0}'.format(size)
    assert entry['input_size'] == size
    assert entry['batch_size'] == 128
    assert entry['dtype'] == 'float64'
    assert entry['optimizer'] == 'adam'
    assert entry['repeats'] == repeats
    assert entry['warmup'] == warmup
    times = entry['times_ms']
    assert len(times) == repeats
    assert all(t > 0 for t in times)
    assert entry['min_ms'] == pytest.approx(min(times))
    assert entry['median_ms'] == pytest.approx(float(np.median(times)))


def test_ac13_benchmark_8x8_runs_outside_repo(tmp_path):
    """AC-13: benchmark --size 8 exits 0, prints cnn_8x8 and writes valid JSON."""
    out  = tmp_path / 'out.json'
    proc = bench(['--size', '8', '--repeats', '2', '--warmup', '1', '--json', str(out)], tmp_path)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert 'cnn_8x8' in proc.stdout
    assert [p.name for p in tmp_path.iterdir()] == ['out.json']
    data = json.loads(out.read_text())
    assert 'numpy_version' in data and 'cpu_count' in data
    assert len(data['results']) == 1
    check_result_shape(data['results'][0], 8, 2, 1)


@pytest.mark.parametrize('bad', [['--size', '16'], ['--repeats', '0'], ['--batch-size', '0'],
                                 ['--warmup', '-1']])
def test_ac13_benchmark_invalid_args_exit_2(tmp_path, bad):
    """AC-13: invalid arguments exit 2, print usage on stderr, write no JSON."""
    out  = tmp_path / 'out.json'
    proc = bench(bad + ['--json', str(out)], tmp_path)
    assert proc.returncode == 2, proc.stdout[-1000:] + proc.stderr[-1000:]
    assert 'usage' in proc.stderr.lower()
    assert not out.exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.slow
def test_ac19_benchmark_28x28(tmp_path):
    """AC-19 (optional): benchmark --size 28 writes one cnn_28x28 result."""
    out  = tmp_path / 'out.json'
    proc = bench(['--size', '28', '--repeats', '1', '--warmup', '0', '--json', str(out)], tmp_path)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    data = json.loads(out.read_text())
    assert len(data['results']) == 1
    assert data['results'][0]['model'] == 'cnn_28x28'


# ================================================================ AC-14 .. AC-16

def test_ac14_library_unchanged():
    """AC-14: git status shows no change under ztlearn/."""
    proc  = run(['git', 'status', '--porcelain', '--', 'ztlearn'])
    assert proc.returncode == 0, proc.stderr
    lines = [l for l in proc.stdout.splitlines() if l.strip()
             and not (l.startswith('??') and '__pycache__' in l)]
    assert lines == [], lines


def test_ac15_existing_conv_pool_tests_pass():
    """AC-15: tests/test_conv_pool.py reports 32 passed and exits 0."""
    proc = pytest_run(['tests/test_conv_pool.py', '-q'])
    assert proc.returncode == 0, proc.stdout[-2000:]
    assert re.search(r'\b32 passed\b', proc.stdout), proc.stdout[-500:]


def test_ac16_setup_py_python_requires():
    """AC-16: setup.py requires >=3.9 and has the 3.9 classifier only."""
    text = (ROOT / 'setup.py').read_text()
    assert re.search(r"REQUIRES_PYTHON\s*=\s*'>=3\.9'", text)
    assert '3.5.0' not in text
    assert 'Programming Language :: Python :: 3.6' not in text
    assert 'Programming Language :: Python :: 3.9' in text


# ================================================================ AC-17 / AC-18 / AC-20

def test_ac17_known_failures_lists_every_xfail(unit_run):
    """AC-17: KNOWN_FAILURES.md names every XFAIL node ID."""
    path = UNIT_DIR / 'KNOWN_FAILURES.md'
    assert path.exists(), 'tests/unit/KNOWN_FAILURES.md does not exist yet'
    text = path.read_text()
    xf   = [k for k, v in unit_run.results.items() if v[0] == 'XFAIL']
    assert xf, 'unit run reported no XFAIL (cannot judge)'
    missing = [k for k in xf if k.replace('tests/unit/', '', 1) not in text]
    assert not missing, missing


def test_ac18_only_adapter_names_layer_contract():
    """AC-18: only layer_adapter.py contains pass_forward, pass_backward or prep_layer."""
    assert (UNIT_DIR / 'layer_adapter.py').exists(), 'tests/unit/layer_adapter.py does not exist yet'
    offenders = []
    for p in UNIT_DIR.rglob('*'):
        if not p.is_file() or p.name == 'layer_adapter.py' or '__pycache__' in p.parts:
            continue
        try:
            text = p.read_text()
        except UnicodeDecodeError:
            continue
        for needle in ('pass_forward', 'pass_backward', 'prep_layer'):
            if needle in text:
                offenders.append((str(p.relative_to(ROOT)), needle))
    assert not offenders, offenders


def test_ac20_unit_suite_under_120_seconds(unit_run):
    """AC-20 (optional): pytest tests/unit completes in under 120 seconds."""
    assert unit_run.returncode == 0
    assert unit_run.elapsed < 120, unit_run.elapsed
