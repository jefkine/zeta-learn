# -*- coding: utf-8 -*-
"""REFAC-002 acceptance tests: unit suite, sabotage, conv/pool, benchmark, scans, docs
(AC-26 .. AC-29, AC-31, AC-34)."""

import json
import os
import py_compile
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE   = Path(__file__).resolve().parent
ROOT   = HERE.parents[2]
PYTHON = sys.executable
BENCH  = ROOT / 'benchmarks' / 'cnn_batch.py'
LINE_RE = re.compile(r'^(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\s+(\S+)(?:\s+-\s+(.*))?$')
REMOVED = ['pass_forward', 'pass_backward', 'prep_layer', 'backward_pass', 'weight_optimizer']


def run(args, cwd = ROOT, plugin = None, timeout = 1500, env_extra = None):
    env = dict(os.environ)
    if plugin is not None:
        env['PYTHONPATH'] = str(HERE) + os.pathsep + env.get('PYTHONPATH', '')
    if env_extra:
        env.update(env_extra)
    return subprocess.run(args, cwd = str(cwd), env = env, capture_output = True, text = True, timeout = timeout)


def pytest_run(targets, extra = (), plugin = None):
    cmd = [PYTHON, '-m', 'pytest'] + list(targets) + list(extra)
    if plugin is not None:
        cmd += ['-p', plugin]
    return run(cmd, plugin = plugin)


def parse(stdout):
    res = {}
    for line in stdout.splitlines():
        m = LINE_RE.match(line.strip())
        if m:
            res[m.group(2)] = (m.group(1), m.group(3))
    return res


def find(res, suffix):
    return [(k, v) for k, v in res.items() if k.endswith(suffix)]


# ------------------------------------------------------------------ AC-26

@pytest.fixture(scope = 'module')
def unit_run():
    proc = pytest_run(['tests/unit', '-q', '-rA'])
    proc.results = parse(proc.stdout)
    return proc


@pytest.fixture(scope = 'module')
def collected():
    return pytest_run(['--collect-only', '-q', 'tests/unit'])


def test_ac26_unit_suite_exits_zero_with_only_passes(unit_run):
    """AC-26: pytest tests/unit -q -rA exits 0 with no failed, error, skipped, xfailed, xpassed."""
    tail = unit_run.stdout[-3000:] + unit_run.stderr[-1000:]
    assert unit_run.returncode == 0, tail
    statuses = {v[0] for v in unit_run.results.values()}
    assert unit_run.results and statuses == {'PASSED'}, (statuses, tail)


def test_ac26_no_xfail_or_skip_in_unit_files():
    """AC-26: no file under tests/unit/ contains xfail or skip."""
    bad = [str(f) for f in (ROOT / 'tests' / 'unit').rglob('*.py')
           if re.search(r'xfail|skip', f.read_text())]
    assert not bad, bad


def test_ac26_known_failures_file_removed():
    """AC-26: tests/unit/KNOWN_FAILURES.md does not exist."""
    assert not (ROOT / 'tests' / 'unit' / 'KNOWN_FAILURES.md').exists()


REQUIRED_LAYERS = ['Activation', 'Dense', 'Dropout', 'Flatten', 'Reshape', 'UpSampling2D', 'MaxPooling2D',
                   'AveragePool2D', 'Conv2D', 'ConvLoop2D', 'BatchNormalization', 'LayerNormalization1D',
                   'RNN', 'GRU', 'LSTM']
REQUIRED_PARAM_IDS = ['Dense-weights', 'Dense-bias', 'Conv2D-weights', 'Conv2D-bias']
REQUIRED_PREFIXES  = ['ConvLoop2D-', 'Embedding-', 'BatchNormalization-', 'LayerNormalization1D-',
                      'RNN-', 'GRU-', 'LSTM-']
ACTIVATIONS = ['elu', 'selu', 'relu', 'tanh', 'linear', 'identity', 'sigmoid', 'softmax', 'softplus',
               'leaky_relu', 'elliot_sigmoid']
OBJECTIVES  = ['MeanSquaredError', 'HellingerDistance', 'HingeLoss', 'BinaryCrossEntropy',
               'CategoricalCrossEntropy', 'KLDivergence', 'HuberLoss']
OPTIMIZERS  = ['sgd', 'adam', 'adamax', 'adagrad', 'rmsprop', 'adadelta', 'sgd_momentum', 'nestrov']
KNOWN_BUGS  = ['test_bug_optimizer_state_lost', 'test_bug_sgd_momentum_kwarg_ignored',
               'test_bug_conv2d_input_shape_overwritten', 'test_bug_batchnorm_per_pixel_parameters',
               'test_bug_backward_uses_updated_weights', 'test_bug_dropout_inference_scaling',
               'test_bug_upsampling2d_backward_drops_gradient', 'test_bug_initializer_discards_seed']


def test_ac26_required_test_ids_are_collected(collected):
    """AC-26: the collection contains every REFAC-001 section 4.3 and 4.4 ID (minus the GRU states)."""
    assert collected.returncode == 0, collected.stdout[-2000:] + collected.stderr[-1000:]
    ids = [l.strip() for l in collected.stdout.splitlines() if '::' in l]
    assert ids, 'nothing collected'
    missing = []

    def need(file, func, param):
        want = '{}::{}[{}]'.format(file, func, param)
        if not any(i == want or i.endswith('/' + want) for i in ids):
            missing.append(want)

    for n in REQUIRED_LAYERS:
        need('test_layer_gradients.py', 'test_input_gradient', n)
    for n in REQUIRED_PARAM_IDS:
        need('test_layer_gradients.py', 'test_parameter_gradient', n)
    for pre in REQUIRED_PREFIXES:
        if not any('test_layer_gradients.py::test_parameter_gradient[' + pre in i for i in ids):
            missing.append('test_parameter_gradient[' + pre + '*]')
    for n in ACTIVATIONS:
        need('test_activation_gradients.py', 'test_derivative', n)
    for n in OBJECTIVES:
        need('test_objective_gradients.py', 'test_derivative', n)
    for n in OPTIMIZERS:
        need('test_optimizer_steps.py', 'test_three_steps', n)
    for n in KNOWN_BUGS:
        if not any('test_known_bugs.py::' + n in i for i in ids):
            missing.append(n)
    assert not missing, missing
    assert not any('GRU-W_states' in i or 'GRU-b_states' in i for i in ids)


# ------------------------------------------------------------------ AC-27

def sabotaged(target, plugin):
    proc = pytest_run([target, '-q', '-rA'], plugin = plugin)
    proc.results = parse(proc.stdout)
    return proc


@pytest.mark.parametrize('target,plugin,case', [
    ('tests/unit/test_layer_gradients.py',      'sabotage_dense_input',  'test_input_gradient[Dense]'),
    ('tests/unit/test_layer_gradients.py',      'sabotage_dense_weight', 'test_parameter_gradient[Dense-weights]'),
    ('tests/unit/test_activation_gradients.py', 'sabotage_tanh',         'test_derivative[tanh]'),
    ('tests/unit/test_objective_gradients.py',  'sabotage_mse',          'test_derivative[MeanSquaredError]'),
    ('tests/unit/test_optimizer_steps.py',      'sabotage_sgd',          'test_three_steps[sgd]'),
], ids = ['dense_input', 'dense_weight', 'tanh', 'mse', 'sgd'])
def test_ac27_sabotage_is_detected(target, plugin, case):
    """AC-27: a 1% (or 2x lr) error makes the named unit test FAILED."""
    proc = sabotaged(target, plugin)
    hits = find(proc.results, case)
    assert hits, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert hits[0][1][0] == 'FAILED', hits


def test_ac27_sgd_case_passes_without_sabotage():
    """AC-27 control: without the plugin test_three_steps[sgd] is PASSED."""
    proc = sabotaged('tests/unit/test_optimizer_steps.py', None)
    hits = find(proc.results, 'test_three_steps[sgd]')
    assert hits, proc.stdout[-2000:]
    assert hits[0][1][0] == 'PASSED', hits


# ------------------------------------------------------------------ AC-28

def test_ac28_conv_pool_suite_32_passed():
    """AC-28: pytest tests/test_conv_pool.py -q reports 32 passed."""
    proc = pytest_run(['tests/test_conv_pool.py', '-q'])
    assert proc.returncode == 0, proc.stdout[-2000:]
    assert re.search(r'\b32 passed\b', proc.stdout), proc.stdout[-500:]


def test_ac28_conv_pool_file_has_no_removed_names():
    """AC-28: tests/test_conv_pool.py contains none of the removed method names."""
    text = (ROOT / 'tests' / 'test_conv_pool.py').read_text()
    found = [n for n in REMOVED + ['layer_parameters', 'append_layer'] if n in text]
    assert not found, found


# ------------------------------------------------------------------ AC-29

def bench(args, cwd, extra = ('-W', 'error::RuntimeWarning')):
    assert BENCH.exists(), 'benchmarks/cnn_batch.py does not exist'
    return run([PYTHON] + list(extra) + [str(BENCH)] + args, cwd = cwd, timeout = 900)


def test_ac29_benchmark_runs_and_writes_json(tmp_path):
    """AC-29: --size 8 --repeats 2 --warmup 1 --json PATH exits 0 with the REFAC-001 JSON format."""
    out  = tmp_path / 'out.json'
    proc = bench(['--size', '8', '--repeats', '2', '--warmup', '1', '--json', str(out)], tmp_path)
    assert proc.returncode == 0, proc.stdout[-1500:] + proc.stderr[-1500:]
    data = json.loads(out.read_text())
    assert isinstance(data['numpy_version'], str) and isinstance(data['cpu_count'], int)
    assert len(data['results']) == 1
    e = data['results'][0]
    assert e['model'] == 'cnn_8x8' and e['input_size'] == 8 and e['batch_size'] == 128
    assert e['dtype'] == 'float64' and e['optimizer'] == 'adam'
    assert e['repeats'] == 2 and e['warmup'] == 1
    assert len(e['times_ms']) == 2 and all(t > 0 for t in e['times_ms'])
    assert e['min_ms'] == pytest.approx(min(e['times_ms']))
    assert e['median_ms'] == pytest.approx(sum(e['times_ms']) / 2)
    assert 'cnn_8x8' in proc.stdout
    assert [p.name for p in tmp_path.iterdir()] == ['out.json']


@pytest.mark.parametrize('args', [['--size', '16'], ['--repeats', '0'], ['--batch-size', '0'], ['--warmup', '-1']])
def test_ac29_invalid_arguments_exit_2(args, tmp_path):
    """AC-29: invalid arguments exit 2 with a usage message and write no JSON."""
    out  = tmp_path / 'out.json'
    proc = bench(args + ['--json', str(out)], tmp_path)
    assert proc.returncode == 2, proc.stdout[-500:] + proc.stderr[-500:]
    assert 'usage' in proc.stderr.lower()
    assert not out.exists()


# ------------------------------------------------------------------ AC-31

def test_ac31_removed_names_absent_from_examples_and_library():
    """AC-31: no .py under examples/ or file under ztlearn/ contains the removed names."""
    files = list((ROOT / 'examples').rglob('*.py')) + list((ROOT / 'ztlearn').rglob('*.py'))
    assert files
    bad = []
    for f in files:
        text = f.read_text()
        for n in REMOVED:
            if n in text:
                bad.append('{}: {}'.format(f.relative_to(ROOT), n))
    assert not bad, bad


def test_ac31_foward_pass_only_where_alias_is_defined():
    """AC-31: foward_pass appears under ztlearn/ only on its alias definition line."""
    bad = []
    for f in (ROOT / 'ztlearn').rglob('*.py'):
        for i, line in enumerate(f.read_text().splitlines(), 1):
            if 'foward_pass' in line and not re.match(r'^\s*(def\s+foward_pass\b|foward_pass\s*=)', line):
                bad.append('{}:{}: {}'.format(f.relative_to(ROOT), i, line.strip()))
    assert not bad, bad


def test_ac31_every_example_compiles(tmp_path):
    """AC-31: every .py file under examples/ compiles."""
    bad = []
    for f in (ROOT / 'examples').rglob('*.py'):
        try:
            py_compile.compile(str(f), cfile = str(tmp_path / 'x.pyc'), doraise = True)
        except py_compile.PyCompileError as exc:
            bad.append(str(exc))
    assert not bad, bad


# ------------------------------------------------------------------ AC-34

DOC_FILES = ([ROOT / 'README.rst'] +
             [f for d in ('source', 'writeups') for f in (ROOT / 'docs' / d).rglob('*')
              if f.is_file() and f.suffix in ('.rst', '.md', '.txt') and '_build' not in f.parts])


def test_ac34_docs_have_no_removed_names():
    """AC-34: README.rst and docs/source, docs/writeups contain none of the removed names."""
    names = REMOVED + ['layer_parameters', 'append_layer']
    bad   = []
    for f in DOC_FILES:
        if f.exists():
            text = f.read_text(errors = 'replace')
            bad += ['{}: {}'.format(f.relative_to(ROOT), n) for n in names if n in text]
    assert not bad, bad


def test_ac34_docs_describe_the_new_contract():
    """AC-34: the docs describe Parameter, build, forward, backward, parameters and Optimizer.step."""
    text = '\n'.join(f.read_text(errors = 'replace') for f in DOC_FILES if f.exists())
    for term in ('Parameter', 'build', 'forward', 'backward', 'parameters'):
        assert term in text, term
    assert re.search(r'optimizer\.step', text, re.I)
