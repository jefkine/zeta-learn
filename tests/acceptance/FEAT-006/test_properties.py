# -*- coding: utf-8 -*-
"""FEAT-006 AC-08: causality (exactly unchanged outputs up to t, exactly 0 gradient for later inputs, in both modes on numpy and torch)
and order (a non-causal block is permutation-equivariant within 1e-10; with either positional layer in front it is not, difference above
1e-3)."""

import numpy as np
import pytest

import f6common as common

T, D = 6, 4
PERM = [4, 2, 5, 0, 3, 1]


def run_pass(kind, backend_name, mode, x, r):
    common.setup(backend_name, mode, 'float64')
    layer = common.make_layer(kind, D, built_len = T, seed = 13)
    return common.pass_for(mode, layer, x, r, backend_name)


def gradient_weights(t):
    """ an upstream gradient that is zero except at position t """
    r = np.zeros((2, T, D))
    r[:, t] = common.gaussian((2, D), 5 + t)
    return r


@pytest.mark.parametrize('t', [0, 2, 4])
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac08_causal_outputs_up_to_t_do_not_change_when_later_inputs_change(backend_name, mode, t):
    """AC-08 / FR-07: with causal = True, replacing the inputs after position t leaves the outputs at positions 0..t exactly unchanged (bit for bit) while the later outputs change; both modes, numpy and torch."""
    common.need(backend_name)
    x  = common.gaussian((2, T, D), 21)
    x2 = x.copy()
    x2[:, t + 1:] = common.gaussian((2, T - t - 1, D), 22)
    r = gradient_weights(t)
    out, _, _  = run_pass('causal', backend_name, mode, x, r)
    out2, _, _ = run_pass('causal', backend_name, mode, x2, r)
    assert np.array_equal(out[:, :t + 1], out2[:, :t + 1])
    assert np.max(np.abs(out[:, t + 1:] - out2[:, t + 1:])) > 1e-6


@pytest.mark.parametrize('t', [0, 2, 4])
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac08_causal_gradient_of_an_output_with_respect_to_later_inputs_is_exactly_zero(backend_name, mode, t):
    """AC-08 / FR-07: with causal = True the gradient with respect to the input at positions after t, for an upstream gradient that is non-zero only at position t, is exactly 0, while the gradient at positions 0..t is not; both modes, numpy and torch."""
    common.need(backend_name)
    x = common.gaussian((2, T, D), 21)
    _, dx, _ = run_pass('causal', backend_name, mode, x, gradient_weights(t))
    assert np.all(dx[:, t + 1:] == 0.0)
    assert np.max(np.abs(dx[:, :t + 1])) > 1e-6


def test_ac08_causality_holds_for_an_rms_block_and_a_block_of_other_heads():
    """AC-08: the exact causality of outputs holds for a causal block with rms normalization and for 4 heads (numpy, manual): changing the inputs after position 2 leaves positions 0..2 unchanged bit for bit and the gradient for later inputs is exactly 0."""
    from ztlearn.dl.layers import TransformerBlock
    common.setup('numpy', 'manual', 'float64')
    for kwargs in ({'normalization': 'rms'}, {'normalization': 'layer', 'units': 3}):
        layer = TransformerBlock(4 if 'units' in kwargs else 2, causal = True, **kwargs)
        layer.name = 'lyr'
        layer.build((T, D))
        common.seed_layer(layer, 13)
        x  = common.gaussian((2, T, D), 21)
        x2 = x.copy()
        x2[:, 3:] = common.gaussian((2, T - 3, D), 22)
        r = gradient_weights(2)
        out, dx, _ = common.manual_pass(layer, x, r)
        out2, _, _ = common.manual_pass(layer, x2, r)
        assert np.array_equal(out[:, :3], out2[:, :3]) and np.all(dx[:, 3:] == 0.0)


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac08_without_causal_outputs_and_gradients_depend_on_every_position(backend_name, mode):
    """AC-08 / section 8: with causal = False the output at position 0 changes when later inputs change, and the gradient of the output at position 0 with respect to every later input is not 0."""
    common.need(backend_name)
    x  = common.gaussian((2, T, D), 21)
    x2 = x.copy()
    x2[:, 1:] = common.gaussian((2, T - 1, D), 22)
    r = gradient_weights(0)
    out, dx, _ = run_pass('block', backend_name, mode, x, r)
    out2, _, _ = run_pass('block', backend_name, mode, x2, r)
    assert np.max(np.abs(out[:, 0] - out2[:, 0])) > 1e-6
    for position in range(1, T):
        assert np.max(np.abs(dx[:, position])) > 1e-9, position


@pytest.mark.parametrize('kind', ['block', 'rms'])
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac08_without_causal_and_without_positions_the_block_is_permutation_equivariant(backend_name, mode, kind):
    """AC-08 / section 8: with causal = False, permuting the time axis of the input permutes the output the same way (within 1e-10), for layer norm and rms norm; both modes, numpy and torch."""
    common.need(backend_name)
    x = common.gaussian((2, T, D), 31)
    r = common.gaussian((2, T, D), 32)
    out, _, _  = run_pass(kind, backend_name, mode, x, r)
    outp, _, _ = run_pass(kind, backend_name, mode, x[:, PERM], r)
    common.assert_close(outp, out[:, PERM], 1e-10, 'output')


def test_ac08_a_causal_block_is_not_permutation_equivariant():
    """AC-08 (control of the property): with causal = True the same permutation does not permute the output (it would if the mask were ignored)."""
    x = common.gaussian((2, T, D), 31)
    z = np.zeros((2, T, D))
    out, _, _  = run_pass('causal', 'numpy', 'manual', x, z)
    outp, _, _ = run_pass('causal', 'numpy', 'manual', x[:, PERM], z)
    assert np.max(np.abs(outp - out[:, PERM])) > 1e-6


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('position', ['pemb', 'penc'])
def test_ac08_with_a_positional_layer_in_front_the_block_is_not_permutation_equivariant(position, backend_name):
    """AC-08 / section 8: PositionalEmbedding or PositionalEncoding followed by a non-causal block: the output on the permuted input differs from the permuted output by more than 1e-3, while without the positional layer it agrees within 1e-10 (same block weights)."""
    common.need(backend_name)
    common.setup(backend_name, 'manual', 'float64')
    block = common.make_layer('block', D, built_len = T, seed = 13)
    pos   = common.make_layer(position, D, built_len = T, seed = 14, scale = 1.0)
    x = common.gaussian((2, T, D), 31)

    def run(layers, v):
        h = common.as_input(v)
        for layer in layers:
            h = layer.forward(h, False)
        return common.to_np(h)

    plain_a, plain_b = run([block], x), run([block], x[:, PERM])
    common.assert_close(plain_b, plain_a[:, PERM], 1e-10, 'without positions')
    with_a, with_b = run([pos, block], x), run([pos, block], x[:, PERM])
    assert np.max(np.abs(with_b - with_a[:, PERM])) > 1e-3
