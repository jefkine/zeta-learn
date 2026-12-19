# -*- coding: utf-8 -*-
"""FEAT-016 AC-03: MultiHeadAttention and TransformerBlock with `mask` (N, T), non-zero = real, applied to the keys. attention_weights[n, h, i, j] is exactly 0
where mask[n, j] == 0 and the rows sum to 1; the output at real positions equals an independent numpy computation (including causal = True, where both masks
hold, and rotary = True) and does not change (bit for bit) when the input values at masked positions change; an all-ones mask equals no mask; a mask of
integers, booleans or floats is accepted. The numpy formulation is checked against the layer without a mask first (control)."""

import numpy as np
import pytest

import f16common as common

LENGTHS = [5, 3, 1]           # real positions per row of N = 3, T = 5
VARIANTS = {'plain': {}, 'causal': dict(causal = True), 'rotary': dict(rotary = True), 'causal_rotary': dict(causal = True, rotary = True)}


def mha(variant, seed = 7):
    common.setup('numpy', 'manual', 'float64')
    return common.make_layer('mha', seed = seed, **VARIANTS[variant])


@pytest.mark.parametrize('variant', VARIANTS)
def test_ac03_control_the_numpy_formulation_equals_the_layer_without_a_mask(variant):
    """AC-03 (control of the oracle): with no mask the layer's output and weights equal the numpy formulation of this file (so that a difference below
    is the mask's)."""
    layer = mha(variant)
    x     = common.layer_inputs('mha')
    out   = common.to_np(layer.forward(common.arr(x), False))
    ref, w = common.attention_np(common.param_dict(layer), 'lyr', x, x, 2, None, layer.causal, layer.rotary)
    common.assert_close(out, ref, 1e-10, 'output')
    common.assert_close(layer.attention_weights, w, 1e-10, 'weights')


@pytest.mark.parametrize('variant', VARIANTS)
def test_ac03_weights_are_exactly_zero_at_masked_keys_and_rows_sum_to_one(variant):
    """AC-03 / section 5: attention_weights[n, h, i, j] == 0 exactly where mask[n, j] == 0, for every head and every query, and every row sums to 1
    (also with causal = True, where position i keeps only the real j <= i)."""
    layer = mha(variant)
    mask  = common.mask_for(LENGTHS, 5)
    layer.forward(common.arr(common.layer_inputs('mha')), False, mask = common.ints(mask))
    w = common.to_np(layer.attention_weights)
    assert w.shape == (3, 2, 5, 5)
    assert np.all(w[np.broadcast_to(mask[:, None, None, :] == 0, w.shape)] == 0.0)
    if not layer.causal:
        assert np.allclose(w.sum(axis = -1), 1.0, atol = 1e-12)
    else:                                   # a query before the first real key (row 1 of a mask [1, 1, 1, 0, 0]: none) cannot occur here: position 0 is real in every row
        assert np.allclose(w.sum(axis = -1), 1.0, atol = 1e-12)


@pytest.mark.parametrize('variant', VARIANTS)
def test_ac03_the_output_equals_an_independent_numpy_computation_at_real_positions(variant):
    """AC-03: the output and the weights equal the numpy formulation with the key mask (and the causal mask and rotary where the layer has them), within 1e-10
    (float64), at every position of the output."""
    layer = mha(variant)
    x     = common.layer_inputs('mha')
    mask  = common.mask_for(LENGTHS, 5)
    out   = common.to_np(layer.forward(common.arr(x), False, mask = common.ints(mask)))
    ref, w = common.attention_np(common.param_dict(layer), 'lyr', x, x, 2, mask, layer.causal, layer.rotary)
    common.assert_close(out, ref, 1e-10, 'output')
    common.assert_close(layer.attention_weights, w, 1e-10, 'weights')


@pytest.mark.parametrize('variant', VARIANTS)
def test_ac03_changing_the_values_at_masked_positions_changes_nothing_at_real_positions(variant):
    """AC-03 / section 5: the inputs at masked positions are replaced by other numbers: the outputs at the real positions (every position i < length of its
    row, which is also every position that may see only real keys) are bit-identical on the same backend."""
    layer = mha(variant)
    x     = common.layer_inputs('mha')
    mask  = common.mask_for(LENGTHS, 5)
    changed = x.copy()
    for n, length in enumerate(LENGTHS):
        changed[n, length:] = 100.0 * (n + 1) + np.arange(5 - length)[:, None]
    a = common.to_np(layer.forward(common.arr(x), False, mask = common.ints(mask)))
    b = common.to_np(layer.forward(common.arr(changed), False, mask = common.ints(mask)))
    for n, length in enumerate(LENGTHS):
        assert np.array_equal(a[n, :length], b[n, :length]), (variant, n)


@pytest.mark.parametrize('variant', VARIANTS)
@pytest.mark.parametrize('kind', ['ones_int', 'ones_bool', 'ones_float'])
def test_ac03_an_all_ones_mask_is_bit_identical_to_no_mask(variant, kind):
    """AC-03 / section 5: a mask of all ones (integer, boolean or float) gives the output and weights of mask = None, bit for bit."""
    layer = mha(variant)
    x     = common.arr(common.layer_inputs('mha'))
    a     = common.to_np(layer.forward(x, False))
    wa    = common.to_np(layer.attention_weights)
    ones  = {'ones_int': np.ones((3, 5), dtype = np.int64), 'ones_bool': np.ones((3, 5), dtype = bool), 'ones_float': np.ones((3, 5))}[kind]
    b     = common.to_np(layer.forward(x, False, mask = common.arr(ones, dtype = {'ones_int': 'int64', 'ones_bool': 'bool', 'ones_float': 'float64'}[kind])))
    assert np.array_equal(a, b) and np.array_equal(wa, common.to_np(layer.attention_weights))


def test_ac03_the_mask_is_kept_untraced_and_in_no_list_or_tuple_attribute():
    """AC-03 / sections 5 and 6: after a masked pass in auto mode no attribute of the layer (sublayers included) holds a Variable, and no attribute of
    the layer is a list or tuple that holds an array of the mask's shape (the mask is not kept in a list or tuple)."""
    from ztlearn import autodiff
    common.setup('numpy', 'auto', 'float64')
    layer = common.make_layer('mha')
    layer.forward(common.arr(common.layer_inputs('mha')), True, mask = common.ints(common.mask_for(LENGTHS, 5)))
    for sub in [layer] + list(layer.sublayers()):
        for key, value in vars(sub).items():
            assert not isinstance(value, autodiff.Variable), key
            if isinstance(value, (list, tuple)):
                assert not any(hasattr(v, 'shape') and tuple(v.shape) == (3, 5) for v in value), key


@pytest.mark.parametrize('variant', ['plain', 'causal'])
def test_ac03_transformer_block_with_a_mask_follows_its_own_attention(variant):
    """AC-03: TransformerBlock.forward(x, mask = m) equals x + attention(norm_1(x), m) followed by the feed-forward branch, computed from the block's own
    norm and feed-forward sublayers and the numpy attention; attention_weights are 0 at masked keys; masked inputs do not change real positions; an all-ones
    mask equals no mask bit for bit."""
    common.setup('numpy', 'manual', 'float64')
    block = common.make_layer('block', causal = (variant == 'causal'))
    x     = common.layer_inputs('block')
    mask  = common.mask_for(LENGTHS, 5)
    out   = common.to_np(block.forward(common.arr(x), False, mask = common.ints(mask)))
    n1, n2, ff = block.norm_1_layer, block.norm_2_layer, block.feed_forward_layer
    h     = common.to_np(n1.forward(common.arr(x), False))
    att, _ = common.attention_np({k.replace('lyr/attention', 'a'): v for k, v in common.param_dict(block).items()}, 'a', h, h, 2, mask, variant == 'causal')
    mid   = x + att
    ref   = mid + common.to_np(ff.forward(n2.forward(common.arr(mid), False), False))
    common.assert_close(out, ref, 1e-10, 'block output')
    w = common.to_np(block.attention_weights)
    assert np.all(w[np.broadcast_to(mask[:, None, None, :] == 0, w.shape)] == 0.0)
    changed = x.copy()
    for n, length in enumerate(LENGTHS):
        changed[n, length:] = 55.0
    other = common.to_np(block.forward(common.arr(changed), False, mask = common.ints(mask)))
    for n, length in enumerate(LENGTHS):
        assert np.array_equal(out[n, :length], other[n, :length])
    plain = common.to_np(block.forward(common.arr(x), False))
    ones  = common.to_np(block.forward(common.arr(x), False, mask = common.ints(np.ones((3, 5)))))
    assert np.array_equal(plain, ones)
