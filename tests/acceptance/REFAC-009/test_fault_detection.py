# -*- coding: utf-8 -*-
"""REFAC-009 AC-08, AC-09, AC-11: fault detection (sabotage in a scratch copy of the library), earlier suites. All of
them run subprocesses and are marked slow."""

import os
import sys

import pytest

import b9common as common

pytestmark = pytest.mark.slow

U = 'tests/unit/'

# case -> (file to edit, text, replacement, test id, backend env)
CASES = {
    'dense_input'  : ('ztlearn/dl/layers/core.py', 'return grad @ B.transpose(self.weights.value)',
                      'return (grad @ B.transpose(self.weights.value)) * 1.01',
                      U + 'test_layer_gradients.py::test_input_gradient[Dense]'),
    'dense_weight' : ('ztlearn/dl/layers/core.py', 'self.weights.grad = B.transpose(self.inputs) @ grad',
                      'self.weights.grad = (B.transpose(self.inputs) @ grad) * 1.01',
                      U + 'test_layer_gradients.py::test_parameter_gradient[Dense-weights]'),
    'tanh'         : ('ztlearn/activations.py', 'return 1 - B.square(self.activation(input_signal))',
                      'return (1 - B.square(self.activation(input_signal))) * 1.01',
                      U + 'test_activation_gradients.py::test_derivative[tanh]'),
    'mse'          : ('ztlearn/objectives.py', 'return B.divide(predictions - targets, predictions.shape[0])',
                      'return B.divide(predictions - targets, predictions.shape[0]) * 1.01',
                      U + 'test_objective_gradients.py::test_derivative[MeanSquaredError]'),
    'sgd'          : ('ztlearn/optimizers.py', 's = B.multiply_into(scratch[0], grad, lr)\n\n        return B.isub(value, s)\n\n\nclass SGDMomentum',
                      's = B.multiply_into(scratch[0], grad, lr * 2.0)\n\n        return B.isub(value, s)\n\n\nclass SGDMomentum',
                      U + 'test_optimizer_steps.py::test_three_steps[sgd]')
}

TORCH = {'ZTLEARN_BACKEND': 'torch'}


def run_in(cwd, test_id, env):
    proc = common.run(common.pytest_cmd([test_id], ['-rA']), extra_env = env, cwd = cwd, pythonpath = [cwd])
    proc.results = common.parse_results(proc.stdout)
    return proc


def status(proc, test_id):
    return proc.results.get(test_id)


@pytest.mark.parametrize('case', list(CASES))
def test_ac09_torch_sabotage_is_detected(case, tmp_path):
    """AC-09: on torch the named unit test passes unsabotaged and FAILS with the library sabotaged (scratch copy)."""
    relpath, old, new, test_id = CASES[case]
    control = run_in(common.ROOT, test_id, TORCH)
    assert status(control, test_id) == 'PASSED', control.stdout[-2000:] + control.stderr[-1000:]

    scratch = common.make_scratch(str(tmp_path / 'scratch'))
    common.inject(scratch, relpath, old, new)
    where = common.run([sys.executable, '-c', 'import ztlearn; print(ztlearn.__file__)'], cwd = scratch, pythonpath = [scratch])
    assert os.path.realpath(scratch) in os.path.realpath(where.stdout), where.stdout
    sab = run_in(scratch, test_id, TORCH)
    assert status(sab, test_id) == 'FAILED', sab.stdout[-2000:] + sab.stderr[-1000:]


def test_ac09_fault_in_torch_backend_only(tmp_path):
    """AC-09: a wrong tanh in torch_backend only makes an activation test fail on torch, while numpy still passes."""
    target = U + 'test_activation_gradients.py'
    scratch = common.make_scratch(str(tmp_path / 'scratch'))
    common.inject(scratch, 'ztlearn/backend/torch_backend.py', 'return _unary_float(torch.tanh, x)',
                  'return _unary_float(torch.tanh, x) * 1.01')
    on_numpy = run_in(scratch, target, {})
    assert on_numpy.returncode == 0, on_numpy.stdout[-2000:] + on_numpy.stderr[-1000:]
    on_torch = run_in(scratch, target, TORCH)
    failed = [k for k, v in on_torch.results.items() if v == 'FAILED']
    assert failed, on_torch.stdout[-2000:] + on_torch.stderr[-1000:]


def test_ac08_refac004_sabotage_tests_still_pass():
    """AC-08: the locked REFAC-004 carried suite's sabotage tests (numpy fault detection) pass."""
    proc = common.run(common.pytest_cmd(['tests/acceptance/REFAC-004/carried_refac002/test_suite.py'],
                                        ['-k', 'ac27']))
    tail = proc.stdout[-2500:] + proc.stderr[-1000:]
    assert proc.returncode == 0, tail
    assert '6 passed' in common.summary_line(proc.stdout), tail


@pytest.mark.parametrize('targets', [['tests/acceptance/REFAC-008'], ['tests/integration'], ['tests/test_conv_pool.py']],
                         ids = ['refac008', 'integration', 'conv_pool'])
def test_ac11_earlier_suites_pass(targets):
    """AC-11: the REFAC-008 acceptance suite (which runs REFAC-004 to 007), tests/integration and
    tests/test_conv_pool.py pass in the default configuration."""
    proc = common.run(common.pytest_cmd(targets), timeout = 6000)
    tail = proc.stdout[-2500:] + proc.stderr[-1000:]
    assert proc.returncode == 0, tail
    last = common.summary_line(proc.stdout)
    assert 'passed' in last and 'failed' not in last and 'error' not in last, tail
