# -*- coding: utf-8 -*-
"""FEAT-005 AC-08: causality (exactly unchanged outputs up to t, exactly 0 gradient for later inputs) and, when not causal, dependence on
every position and permutation equivariance. Both layers, both modes, on numpy and on torch (float64)."""

import numpy as np
import pytest

import f5common as common

T, D = 6, 4


def run_pass(kind, causal, backend_name, mode, x, r):
    common.setup(backend_name, mode, 'float64')
    layer = common.make_layer(kind, D, built_len = T, heads = 2, causal = causal, seed = 13)
    return common.pass_for(mode, layer, x, r, backend_name)


def gradient_weights(t):
    """ an upstream gradient that is zero except at position t """
    r = np.zeros((2, T, D))
    r[:, t] = common.gaussian((2, D), 5 + t)
    return r


@pytest.mark.parametrize('t', [0, 2, 4])
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac08_causal_outputs_up_to_t_do_not_change_when_later_inputs_change(kind, backend_name, mode, t):
    """AC-08 / FR-04: with causal = True, replacing the inputs after position t leaves the outputs at positions 0..t exactly unchanged (bit for bit) while the later outputs change; both modes, numpy and torch."""
    common.need(backend_name)
    x  = common.gaussian((2, T, D), 21)
    x2 = x.copy()
    x2[:, t + 1:] = common.gaussian((2, T - t - 1, D), 22)
    r = gradient_weights(t)
    out, _, _  = run_pass(kind, True, backend_name, mode, x, r)
    out2, _, _ = run_pass(kind, True, backend_name, mode, x2, r)
    assert np.array_equal(out[:, :t + 1], out2[:, :t + 1])
    assert np.max(np.abs(out[:, t + 1:] - out2[:, t + 1:])) > 1e-6


@pytest.mark.parametrize('t', [0, 2, 4])
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac08_causal_gradient_of_an_output_with_respect_to_later_inputs_is_exactly_zero(kind, backend_name, mode, t):
    """AC-08 / FR-04: with causal = True the gradient with respect to the input at positions after t, for an upstream gradient that is non-zero only at position t, is exactly 0, while the gradient at positions 0..t is not; both modes, numpy and torch."""
    common.need(backend_name)
    x = common.gaussian((2, T, D), 21)
    _, dx, _ = run_pass(kind, True, backend_name, mode, x, gradient_weights(t))
    assert np.all(dx[:, t + 1:] == 0.0)
    assert np.max(np.abs(dx[:, :t + 1])) > 1e-6


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac08_without_causal_outputs_and_gradients_depend_on_every_position(kind, backend_name, mode):
    """AC-08 / section 8: with causal = False the output at position 0 changes when later inputs change, and the gradient of the output at position 0 with respect to the later inputs is not 0."""
    common.need(backend_name)
    x  = common.gaussian((2, T, D), 21)
    x2 = x.copy()
    x2[:, 1:] = common.gaussian((2, T - 1, D), 22)
    r = gradient_weights(0)
    out, dx, _ = run_pass(kind, False, backend_name, mode, x, r)
    out2, _, _ = run_pass(kind, False, backend_name, mode, x2, r)
    assert np.max(np.abs(out[:, 0] - out2[:, 0])) > 1e-6
    assert np.max(np.abs(dx[:, 1:])) > 1e-6
    for position in range(1, T):
        assert np.max(np.abs(dx[:, position])) > 1e-9, position


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('kind', common.KINDS)
def test_ac08_without_causal_the_layer_is_permutation_equivariant(kind, backend_name, mode):
    """AC-08 / section 8: with causal = False, permuting the time axis of the input permutes the output the same way (within 1e-10); both modes, numpy and torch."""
    common.need(backend_name)
    x    = common.gaussian((2, T, D), 31)
    perm = [4, 2, 5, 0, 3, 1]
    r    = common.gaussian((2, T, D), 32)
    out, _, _  = run_pass(kind, False, backend_name, mode, x, r)
    outp, _, _ = run_pass(kind, False, backend_name, mode, x[:, perm], r)
    common.assert_close(outp, out[:, perm], 1e-10, 'output')


@pytest.mark.parametrize('kind', common.KINDS)
def test_ac08_a_causal_layer_is_not_permutation_equivariant(kind):
    """AC-08 (control of the property): with causal = True the same permutation does not permute the output (it would if the mask were ignored)."""
    x    = common.gaussian((2, T, D), 31)
    perm = [4, 2, 5, 0, 3, 1]
    out, _, _  = run_pass(kind, True, 'numpy', 'manual', x, np.zeros((2, T, D)))
    outp, _, _ = run_pass(kind, True, 'numpy', 'manual', x[:, perm], np.zeros((2, T, D)))
    assert np.max(np.abs(outp - out[:, perm])) > 1e-6
