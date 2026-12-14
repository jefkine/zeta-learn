# -*- coding: utf-8 -*-
"""FEAT-003 AC-07: layer forward against Python-loop references (section 4)."""

import numpy as np
import pytest

import f3common as common

KINDS = common.KINDS
D     = 5


def run_forward(kind, x, dtype, random_params, eps = None, training = True):
    """ (output as numpy, the gamma and beta actually used, as float64 numpy) """
    common.setup('numpy', 'manual', dtype)
    layer = common.make_layer(kind, x.shape[1:], eps = eps)
    if random_params:
        gamma, beta = common.random_gamma_beta(x.shape[-1])
        common.set_params(layer, gamma, beta if kind == 'ln' else None)
    pm    = common.param_map(layer)
    gamma = common.to_np(pm['gamma'].value).astype(np.float64)
    beta  = common.to_np(pm['beta'].value).astype(np.float64) if kind == 'ln' else np.zeros(x.shape[-1])
    xin   = common.as_input(x)
    out   = common.to_np(layer.forward(xin, training))
    return out, gamma, beta, common.to_np(xin).astype(np.float64)


def tol(dtype):
    return 1e-12 if dtype == 'float64' else 1e-5


@pytest.mark.parametrize('random_params', [False, True], ids = ['start', 'random'])
@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('case', [c[0] for c in common.forward_cases(D)])
@pytest.mark.parametrize('kind', KINDS)
def test_ac07_forward_equals_the_loop_reference_for_the_cases_of_section8(kind, case, dtype, random_params):
    """AC-07: forward equals the Python-loop reference within 1e-12 (float64) / 1e-5 (float32) for: random rows, batch of 1, an all-zero row, a constant row, values of 1e6 and 1e-6, D = 1; with starting and with random gamma and beta."""
    x = dict(common.forward_cases(D))[case]
    out, gamma, beta, xin = run_forward(kind, x, dtype, random_params)
    assert out.dtype.name == dtype and out.shape == x.shape
    ref = common.ref_forward(kind, xin, gamma, beta, common.DEFAULT_EPS[kind])
    common.assert_close(out, ref, atol = tol(dtype), label = '{} {}'.format(kind, case))


@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('d', [1, 8])
@pytest.mark.parametrize('rank', [2, 3, 4])
@pytest.mark.parametrize('kind', KINDS)
def test_ac07_forward_for_ranks_2_3_and_4(kind, rank, d, dtype):
    """AC-07: forward equals the reference for inputs of rank 2, 3 and 4 (last axis of 1 and of 8), random gamma and beta."""
    x = common.gaussian(common.shape_for_rank(rank, d), 5, 2.0)
    out, gamma, beta, xin = run_forward(kind, x, dtype, True)
    assert out.shape == x.shape
    common.assert_close(out, common.ref_forward(kind, xin, gamma, beta, common.DEFAULT_EPS[kind]), atol = tol(dtype), label = 'rank {}'.format(rank))


@pytest.mark.parametrize('eps', [1e-2, 1e-8])
@pytest.mark.parametrize('kind', KINDS)
def test_ac07_eps_is_inside_the_square_root(kind, eps):
    """AC-07 / section 4: with another eps the output equals the reference with that eps (eps inside the root), on a row with a small spread."""
    x = 0.05 * common.gaussian((3, 6), 7)
    out, gamma, beta, xin = run_forward(kind, x, 'float64', True, eps = eps)
    common.assert_close(out, common.ref_forward(kind, xin, gamma, beta, eps), atol = 1e-12, label = 'eps {}'.format(eps))


@pytest.mark.parametrize('dtype', common.DTYPES)
def test_ac07_section5_layer_normalization_values(dtype):
    """AC-07 / section 5: LayerNormalization on [[1, 2, 3, 4]] with fresh weights gives [[-1.3416, -0.4472, 0.4472, 1.3416]] to 4 places."""
    out, _, _, _ = run_forward('ln', np.array([[1., 2., 3., 4.]]), dtype, False)
    assert np.allclose(out, [[-1.3416, -0.4472, 0.4472, 1.3416]], rtol = 0, atol = 5e-5)


@pytest.mark.parametrize('dtype', common.DTYPES)
def test_ac07_section5_rmsnorm_values(dtype):
    """AC-07 / section 5: RMSNorm on [[3, 4]] with fresh weights gives [[0.8485, 1.1314]] to 4 places (r = sqrt(12.5))."""
    out, _, _, _ = run_forward('rms', np.array([[3., 4.]]), dtype, False)
    assert np.allclose(out, [[0.8485, 1.1314]], rtol = 0, atol = 5e-5)


@pytest.mark.parametrize('kind', KINDS)
def test_ac07_d1_values_of_section8(kind):
    """AC-07 / section 8: with D = 1 LayerNormalization gives beta and RMSNorm gives gamma * x / sqrt(x^2 + eps)."""
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer(kind, (1,))
    common.set_params(layer, [1.7], [0.3] if kind == 'ln' else None)
    x   = np.array([[2.0], [-0.5], [0.0]])
    out = common.to_np(layer.forward(common.as_input(x), False)).ravel()
    if kind == 'ln':
        assert np.allclose(out, 0.3, rtol = 0, atol = 1e-12)
    else:
        ref = [1.7 * v / (v * v + 1e-6) ** 0.5 for v in (2.0, -0.5, 0.0)]
        assert np.allclose(out, ref, rtol = 0, atol = 1e-12)


@pytest.mark.parametrize('kind', KINDS)
def test_ac07_training_flag_does_not_change_the_result(kind):
    """AC-07 / section 4: the output for training = True equals the output for training = False exactly, and is the same on a second call."""
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer(kind, (3, 6))
    gamma, beta = common.random_gamma_beta(6)
    common.set_params(layer, gamma, beta if kind == 'ln' else None)
    x = common.as_input(common.gaussian((4, 3, 6), 9))
    a = common.to_np(layer.forward(x, True))
    b = common.to_np(layer.forward(x, False))
    c = common.to_np(layer.forward(x, True))
    assert np.array_equal(a, b) and np.array_equal(a, c)
    assert layer.buffers() == {}


@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('kind', KINDS)
def test_ac07_the_input_is_not_modified(kind, dtype):
    """AC-07: forward leaves the input array bit-for-bit as it was."""
    common.setup('numpy', 'manual', dtype)
    layer = common.make_layer(kind, (3, 6))
    x      = common.as_input(common.gaussian((4, 3, 6), 9))
    before = common.to_np(x)
    layer.forward(x, True)
    assert np.array_equal(common.to_np(x), before)


def forward_np(kind, x, gamma = None, beta = None):
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer(kind, x.shape[1:])
    if gamma is not None:
        common.set_params(layer, gamma, beta)
    return common.to_np(layer.forward(common.as_input(x), False))


def test_ac07_scale_behaviour_of_layer_normalization():
    """AC-07 / section 8: LayerNormalization's normalised values are unchanged by adding a constant to a row (1e-9) and, up to eps, by scaling it (1e-5)."""
    x = 10. * common.gaussian((4, 8), 3)
    base = forward_np('ln', x)
    assert np.allclose(forward_np('ln', x + 123.456), base, rtol = 0, atol = 1e-9)
    assert np.allclose(forward_np('ln', 3.0 * x), base, rtol = 0, atol = 1e-5)
    assert np.allclose(forward_np('ln', 0.25 * x), base, rtol = 0, atol = 1e-5)


def test_ac07_scale_behaviour_of_rmsnorm():
    """AC-07 / section 8: RMSNorm's normalised values are unchanged, up to eps, by scaling a row (1e-5), but not by adding a constant."""
    x = 10. * common.gaussian((4, 8), 3)
    base = forward_np('rms', x)
    assert np.allclose(forward_np('rms', 3.0 * x), base, rtol = 0, atol = 1e-5)
    assert np.allclose(forward_np('rms', 0.25 * x), base, rtol = 0, atol = 1e-5)
    assert not np.allclose(forward_np('rms', x + 20.0), base, rtol = 0, atol = 1e-2)


@pytest.mark.parametrize('kind', KINDS)
def test_ac07_gamma_and_beta_scale_and_shift_the_normalised_values(kind):
    """AC-07: with gamma and beta set, the output is gamma * n (+ beta) where n is the output with the starting weights."""
    x = common.gaussian((3, 2, 6), 4)
    n = forward_np(kind, x)
    gamma, beta = common.random_gamma_beta(6)
    out = forward_np(kind, x, gamma, beta if kind == 'ln' else None)
    assert np.allclose(out, gamma * n + (beta if kind == 'ln' else 0.0), rtol = 0, atol = 1e-12)
