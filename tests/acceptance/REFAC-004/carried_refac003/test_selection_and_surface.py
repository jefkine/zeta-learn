# -*- coding: utf-8 -*-
"""REFAC-003 AC-01, AC-02, AC-03: backend selection and the function surface."""

import os
import inspect
import subprocess
import sys

import pytest

from carried003_common import ROOT


def run_python(code, backend_env = None):
    """ run code in a fresh interpreter; backend_env None means the variable is unset """
    env = {k: v for k, v in os.environ.items() if k != 'ZTLEARN_BACKEND'}
    env['PYTHONPATH'] = ROOT + os.pathsep + env.get('PYTHONPATH', '')
    if backend_env is not None:
        env['ZTLEARN_BACKEND'] = backend_env
    return subprocess.run([sys.executable, '-c', code], capture_output = True, text = True, env = env,
                          cwd = ROOT, timeout = 120)


# ------------------------------------------------------------------ AC-01

@pytest.mark.parametrize('value', [None, '', 'numpy'])
def test_ac01_default_and_numpy_select_numpy(value):
    """AC-01: ZTLEARN_BACKEND unset, empty or 'numpy' gives get_backend() == 'numpy'."""
    proc = run_python('import ztlearn.backend as B; print(B.get_backend())', value)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.strip().splitlines()[-1] == 'numpy'


@pytest.mark.parametrize('value', ['nope', 'NumPy', 'NUMPY'])
def test_ac01_unknown_or_wrong_case_name_fails_import(value):
    """AC-01: an unknown (or wrongly cased) ZTLEARN_BACKEND makes the import exit non-zero with
    a ValueError whose message names numpy (the name is case-sensitive)."""
    proc = run_python('import ztlearn.backend', value)
    assert proc.returncode != 0
    assert 'ValueError' in proc.stderr, proc.stderr[-2000:]
    assert 'numpy' in proc.stderr.split('ValueError')[-1]


def test_ac01_in_process_backend_is_numpy(B):
    """AC-01: in this process (variable unset in the test run) the backend is numpy."""
    if os.environ.get('ZTLEARN_BACKEND'):
        pytest.skip('ZTLEARN_BACKEND is set in the environment of this run')
    assert B.get_backend() == 'numpy'


# ------------------------------------------------------------------ AC-02

def test_ac02_set_backend_numpy_succeeds(B):
    """AC-02: set_backend('numpy') succeeds, also when numpy is already active (no-op)."""
    B.set_backend('numpy')
    B.set_backend('numpy')
    assert B.get_backend() == 'numpy'
    assert tuple(B.zeros((2, 3)).shape) == (2, 3)


@pytest.mark.parametrize('name', ['nope', 'NumPy', '', 'tensorflow'])
def test_ac02_set_backend_unknown_raises_and_keeps_active(B, name):
    """AC-02: an unknown name raises ValueError listing the available names; nothing changes."""
    before = B.get_backend()
    with pytest.raises(ValueError) as info:
        B.set_backend(name)
    assert 'numpy' in str(info.value)
    assert B.get_backend() == before
    assert B.zeros((1,)).shape == (1,)


def test_ac02_unknown_attribute_raises_attribute_error(B):
    """AC-02: a name that is not in the surface raises AttributeError."""
    with pytest.raises(AttributeError):
        B.this_function_does_not_exist
    assert not hasattr(B, 'definitely_not_a_backend_function')


def test_ac02_backend_reachable_from_ztlearn():
    """AC-02: ztlearn.backend and `from ztlearn import backend` are the same module."""
    import ztlearn
    from ztlearn import backend
    assert ztlearn.backend is backend


# ------------------------------------------------------------------ AC-03

# name -> list of (parameter name, default); default None marks "no default"
NO_DEFAULT = object()
SIGNATURES = {
    # creation
    'zeros'         : [('shape', NO_DEFAULT), ('dtype', None)],
    'ones'          : [('shape', NO_DEFAULT), ('dtype', None)],
    'zeros_like'    : [('x', NO_DEFAULT), ('dtype', None)],
    'eye'           : [('n_rows', NO_DEFAULT), ('n_cols', None), ('dtype', None)],
    'arange'        : [('start', NO_DEFAULT), ('stop', None), ('step', 1), ('dtype', None)],
    'asarray'       : [('obj', NO_DEFAULT), ('dtype', None)],
    # elementwise
    'add'           : [('x1', NO_DEFAULT), ('x2', NO_DEFAULT)],
    'subtract'      : [('x1', NO_DEFAULT), ('x2', NO_DEFAULT)],
    'multiply'      : [('x1', NO_DEFAULT), ('x2', NO_DEFAULT)],
    'divide'        : [('x1', NO_DEFAULT), ('x2', NO_DEFAULT)],
    'exp'           : [('x', NO_DEFAULT)],
    'log'           : [('x', NO_DEFAULT)],
    'sqrt'          : [('x', NO_DEFAULT)],
    'square'        : [('x', NO_DEFAULT)],
    'abs'           : [('x', NO_DEFAULT)],
    'maximum'       : [('x1', NO_DEFAULT), ('x2', NO_DEFAULT)],
    'clip'          : [('x', NO_DEFAULT), ('min', None), ('max', None)],
    'where'         : [('condition', NO_DEFAULT), ('x1', NO_DEFAULT), ('x2', NO_DEFAULT)],
    'tanh'          : [('x', NO_DEFAULT)],
    'sign'          : [('x', NO_DEFAULT)],
    # reductions
    'sum'           : [('x', NO_DEFAULT), ('axis', None), ('keepdims', False)],
    'mean'          : [('x', NO_DEFAULT), ('axis', None), ('keepdims', False)],
    'var'           : [('x', NO_DEFAULT), ('axis', None), ('keepdims', False)],
    'max'           : [('x', NO_DEFAULT), ('axis', None), ('keepdims', False)],
    'prod'          : [('x', NO_DEFAULT), ('axis', None), ('keepdims', False)],
    'argmax'        : [('x', NO_DEFAULT), ('axis', None), ('keepdims', False)],
    # linear algebra
    'matmul'        : [('x1', NO_DEFAULT), ('x2', NO_DEFAULT)],
    'transpose'     : [('x', NO_DEFAULT), ('axes', None)],
    'tensordot'     : [('x1', NO_DEFAULT), ('x2', NO_DEFAULT), ('axes', 2)],
    # shape
    'reshape'       : [('x', NO_DEFAULT), ('shape', NO_DEFAULT)],
    'concatenate'   : [('arrays', NO_DEFAULT), ('axis', 0)],
    'stack'         : [('arrays', NO_DEFAULT), ('axis', 0)],
    'repeat'        : [('x', NO_DEFAULT), ('repeats', NO_DEFAULT), ('axis', None)],
    'pad'           : [('x', NO_DEFAULT), ('pad_width', NO_DEFAULT), ('mode', 'constant'), ('constant_values', 0)],
    # random
    'normal'        : [('loc', 0.0), ('scale', 1.0), ('size', None), ('dtype', None)],
    'uniform'       : [('low', 0.0), ('high', 1.0), ('size', None), ('dtype', None)],
    'dropout_mask'  : [('shape', NO_DEFAULT), ('keep_prob', NO_DEFAULT), ('dtype', None)],
    'permutation'   : [('n', NO_DEFAULT)],
    # in-place-or-return
    'iadd'          : [('x', NO_DEFAULT), ('y', NO_DEFAULT)],
    'isub'          : [('x', NO_DEFAULT), ('y', NO_DEFAULT)],
    'imul'          : [('x', NO_DEFAULT), ('y', NO_DEFAULT)],
    # network primitives
    'conv2d_forward'       : [('x', NO_DEFAULT), ('weights', NO_DEFAULT), ('bias', NO_DEFAULT), ('strides', NO_DEFAULT), ('padding', NO_DEFAULT)],
    'conv2d_backward'      : [('grad', NO_DEFAULT), ('cache', NO_DEFAULT)],
    'max_pool2d_forward'   : [('x', NO_DEFAULT), ('pool_size', NO_DEFAULT), ('strides', NO_DEFAULT), ('padding', NO_DEFAULT)],
    'max_pool2d_backward'  : [('grad', NO_DEFAULT), ('cache', NO_DEFAULT)],
    'avg_pool2d_forward'   : [('x', NO_DEFAULT), ('pool_size', NO_DEFAULT), ('strides', NO_DEFAULT), ('padding', NO_DEFAULT)],
    'avg_pool2d_backward'  : [('grad', NO_DEFAULT), ('cache', NO_DEFAULT)],
    'embedding_lookup'     : [('weights', NO_DEFAULT), ('indices', NO_DEFAULT)],
    'embedding_backward'   : [('grad', NO_DEFAULT), ('indices', NO_DEFAULT), ('num_embeddings', NO_DEFAULT)],
    # conversion
    'to_numpy'      : [('x', NO_DEFAULT)],
    'floatx'        : [],
    'set_floatx'    : [('name', NO_DEFAULT)],
    'shape'         : [('x', NO_DEFAULT)],
    'dtype'         : [('x', NO_DEFAULT)],
}


@pytest.mark.parametrize('name', sorted(SIGNATURES))
def test_ac03_function_is_attribute_of_backend(B, name):
    """AC-03: every function of sections 4.2 and 4.3 is an attribute of ztlearn.backend."""
    assert hasattr(B, name), name
    assert callable(getattr(B, name))


@pytest.mark.parametrize('name', sorted(SIGNATURES))
def test_ac03_parameter_names_order_and_defaults(B, name):
    """AC-03: the function accepts the listed arguments by position and by keyword name, in the
    listed order, with the listed defaults."""
    parameters = list(inspect.signature(getattr(B, name)).parameters.values())
    expected   = SIGNATURES[name]
    assert [p.name for p in parameters] == [n for n, _ in expected], name
    for p, (_, default) in zip(parameters, expected):
        if default is NO_DEFAULT:
            assert p.default is inspect.Parameter.empty, '{}.{} should have no default'.format(name, p.name)
        else:
            assert p.default == default and type(p.default) is type(default), '{}.{}'.format(name, p.name)
        assert p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,), '{}.{} must be positional-or-keyword'.format(name, p.name)


def test_ac03_numpy_backend_all_lists_the_surface(B):
    """AC-03: the reference module exports every function of the surface."""
    from ztlearn.backend import numpy_backend
    missing = sorted(set(SIGNATURES) - set(numpy_backend.__all__))
    assert not missing, missing
