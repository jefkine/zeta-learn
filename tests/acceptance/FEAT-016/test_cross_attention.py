# -*- coding: utf-8 -*-
"""FEAT-016 AC-04: CrossAttention and DecoderBlock with `context_mask` (N, S), non-zero = real context. The weights of the cross-attention (cross_attention_weights
of the decoder block) are exactly 0 at masked context positions, the rows sum to 1, the output equals an independent numpy computation and does not change
(bit for bit) when the context values at masked positions change; an all-ones mask equals no mask; the decoder's own attention gets no padding mask."""

import numpy as np
import pytest

import f16common as common

LENGTHS = [6, 4, 2]       # real context positions per row (S = 6)


def pair(kind, **kw):
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer(kind, **kw)
    x, c  = common.layer_inputs(kind)
    return layer, x, c, common.mask_for(LENGTHS, 6)


def test_ac04_cross_attention_matches_numpy_with_a_context_mask():
    """AC-04: CrossAttention.forward([x, context], context_mask = m) has attention_weights[n, h, i, j] == 0 exactly where m[n, j] == 0, rows summing to 1, and
    its output and weights equal the numpy formulation (queries from x, keys and values from the context) within 1e-10."""
    layer, x, c, mask = pair('cross')
    out = common.to_np(layer.forward([common.arr(x), common.arr(c)], False, context_mask = common.ints(mask)))
    ref, w = common.attention_np(common.param_dict(layer), 'lyr', x, c, 2, mask)
    common.assert_close(out, ref, 1e-10, 'output')
    got = common.to_np(layer.attention_weights)
    assert got.shape == (3, 2, 5, 6) and np.all(got[np.broadcast_to(mask[:, None, None, :] == 0, got.shape)] == 0.0)
    assert np.allclose(got.sum(axis = -1), 1.0, atol = 1e-12)
    common.assert_close(got, w, 1e-10, 'weights')


def test_ac04_cross_attention_without_a_mask_matches_the_same_formulation():
    """AC-04 (control of the oracle): with no mask the layer equals the numpy formulation."""
    layer, x, c, _ = pair('cross')
    out = common.to_np(layer.forward([common.arr(x), common.arr(c)], False))
    common.assert_close(out, common.attention_np(common.param_dict(layer), 'lyr', x, c, 2)[0], 1e-10, 'output')


def test_ac04_masked_context_values_change_nothing_and_an_all_ones_mask_equals_no_mask():
    """AC-04 / section 5: changing the context values at masked positions leaves the output bit-identical at every position of x; a mask of all ones is
    bit-identical to no mask."""
    layer, x, c, mask = pair('cross')
    changed = c.copy()
    for n, length in enumerate(LENGTHS):
        changed[n, length:] = 77.0 + n
    a = common.to_np(layer.forward([common.arr(x), common.arr(c)], False, context_mask = common.ints(mask)))
    b = common.to_np(layer.forward([common.arr(x), common.arr(changed)], False, context_mask = common.ints(mask)))
    assert np.array_equal(a, b)
    plain = common.to_np(layer.forward([common.arr(x), common.arr(c)], False))
    ones  = common.to_np(layer.forward([common.arr(x), common.arr(c)], False, context_mask = common.ints(np.ones((3, 6)))))
    assert np.array_equal(plain, ones)


@pytest.mark.parametrize('causal', [True, False])
def test_ac04_decoder_block_masks_only_the_context(causal):
    """AC-04: DecoderBlock.forward([x, context], context_mask = m): cross_attention_weights are exactly 0 at masked context positions, the block's own
    attention_weights equal those of the same call with no mask (no padding mask on the decoder's own attention), the output equals the three lines of the
    block computed from its own norm, feed-forward sublayers and the numpy cross-attention, and masked context values change nothing; an all-ones mask equals
    no mask bit for bit."""
    layer, x, c, mask = pair('decoder', causal = causal)
    given = layer.forward([common.arr(x), common.arr(c)], False, context_mask = common.ints(mask))
    out   = common.to_np(given)
    self_w = common.to_np(layer.attention_weights)
    cw = common.to_np(layer.cross_attention_weights)
    assert np.all(cw[np.broadcast_to(mask[:, None, None, :] == 0, cw.shape)] == 0.0) and np.allclose(cw.sum(axis = -1), 1.0, atol = 1e-12)
    p = common.param_dict(layer)
    h1 = common.to_np(layer.norm_1_layer.forward(common.arr(x), False))
    a1, w1 = common.attention_np({k.replace('lyr/attention', 'a'): v for k, v in p.items()}, 'a', h1, h1, 2, None, causal)
    first = x + a1
    h2 = common.to_np(layer.norm_2_layer.forward(common.arr(first), False))
    a2, w2 = common.attention_np({k.replace('lyr/cross_attention', 'c'): v for k, v in p.items()}, 'c', h2, c, 2, mask)
    second = first + a2
    ref = second + common.to_np(layer.feed_forward_layer.forward(layer.norm_3_layer.forward(common.arr(second), False), False))
    common.assert_close(out, ref, 1e-10, 'output')
    common.assert_close(self_w, w1, 1e-10, 'own attention weights')
    common.assert_close(cw, w2, 1e-10, 'cross weights')
    changed = c.copy()
    for n, length in enumerate(LENGTHS):
        changed[n, length:] = -33.0
    other = common.to_np(layer.forward([common.arr(x), common.arr(changed)], False, context_mask = common.ints(mask)))
    assert np.array_equal(out, other)
    plain = common.to_np(layer.forward([common.arr(x), common.arr(c)], False))
    ones  = common.to_np(layer.forward([common.arr(x), common.arr(c)], False, context_mask = common.ints(np.ones((3, 6)))))
    assert np.array_equal(plain, ones)
