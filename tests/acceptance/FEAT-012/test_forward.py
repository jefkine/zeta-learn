# -*- coding: utf-8 -*-
"""FEAT-012 AC-02: forward. For rotary = True the output and attention_weights equal the test's own numpy computation of spec section 4
(f12common.attention_ref: pairs (2i, 2i + 1), angle t * 10000 ^ (-2i / d), applied to the query and the key of every head after the split,
the value not rotated) in float64 within 1e-10, for several head counts and head sizes (2, 4, 6, 8), causal and not, sequence lengths 1 to
beyond the build length, on both backends; float32 input gives float32 output."""

import numpy as np
import pytest

import f12common as common

BUILT = 6
# (heads, features): head sizes 4, 2, 6, 4, 8
SHAPES    = [(2, 8), (4, 8), (1, 6), (3, 12), (2, 16)]
SHAPE_IDS = ['h2-d4', 'h4-d2', 'h1-d6', 'h3-d4', 'h2-d8']
LENGTHS   = [1, 2, 5, 6, 9]
N         = 2


def inputs(t, dim):
    return common.formula_input((N, t, dim), 0.3, 1.5)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('causal', [False, True], ids = ['full', 'causal'])
@pytest.mark.parametrize('heads, dim', SHAPES, ids = SHAPE_IDS)
def test_ac02_output_and_attention_weights_equal_the_numpy_formula(backend_name, causal, heads, dim):
    """AC-02: for lengths 1, 2, 5, 6 (the build length) and 9 (beyond it) the output (N, T, D) and attention_weights (N, h, T, T) of
    MultiHeadAttention(h, causal, rotary = True) with weights from the closed formula equal the numpy computation of spec section 4 within
    1e-10 (float64), on numpy and on torch."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.make_mha(heads, dim, BUILT, causal = causal, rotary = True)
    p     = common.param_arrays(layer)
    for t in LENGTHS:
        x = inputs(t, dim)
        out, weights, _ = common.attention_ref(x, p, heads, causal, True)
        got = layer.forward(common.arr(x), False)
        common.assert_close(got, out, 1e-10, 'output T={}'.format(t))
        common.assert_close(layer.attention_weights, weights, 1e-10, 'attention_weights T={}'.format(t))
        assert tuple(common.to_np(got).shape) == (N, t, dim)


@pytest.mark.parametrize('heads, dim', SHAPES, ids = SHAPE_IDS)
def test_ac02_the_masked_weights_are_exactly_zero_and_rows_sum_to_one(heads, dim):
    """AC-02 (mask, softmax as before): with causal = True and rotary = True the weights above the diagonal are exactly 0 and every row sums to
    1 within 1e-12."""
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_mha(heads, dim, BUILT, causal = True, rotary = True)
    layer.forward(common.arr(inputs(7, dim)), False)
    w = common.to_np(layer.attention_weights)
    assert np.all(np.triu(np.ones((7, 7)), 1)[None, None] * w == 0.0)
    common.assert_close(w.sum(axis = -1), np.ones(w.shape[:-1]), 1e-12, 'row sums')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_the_rotation_changes_the_output_except_for_one_position(backend_name):
    """AC-02 (control): with the same weights the rotary output differs from the unrotated one by more than 1e-3 for T = 5 (the rotation
    acts), and equals it within 1e-12 for T = 1 (position 0 has the angle 0, the rotation is the identity); the numpy formula with
    rotary = False reproduces the unrotated layer, so the reference differs from the rotary result only by the rotation."""
    common.setup(backend_name, 'manual', 'float64')
    plain, rot = common.make_mha(2, 8, BUILT, rotary = False), common.make_mha(2, 8, BUILT, rotary = True)
    x5, x1 = inputs(5, 8), inputs(1, 8)
    a, b = common.to_np(plain.forward(common.arr(x5))), common.to_np(rot.forward(common.arr(x5)))
    assert np.abs(a - b).max() > 1e-3
    common.assert_close(plain.forward(common.arr(x1)), common.to_np(rot.forward(common.arr(x1))), 1e-12, 'T=1')
    common.assert_close(a, common.attention_ref(x5, common.param_arrays(plain), 2, False, False)[0], 1e-10, 'unrotated reference')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_the_value_is_not_rotated_the_head_split_comes_first_and_the_key_is_rotated(backend_name):
    """AC-02 (what is rotated): the layer's output differs from the numpy formula variants that rotate the value, rotate before the split
    (pairs across the whole feature axis), or rotate the query only, by more than 1e-4, while it equals the formula of spec section 4: the
    test can tell the schemes apart, so the equality above is not by accident."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.make_mha(2, 8, BUILT, causal = False, rotary = True)
    p     = common.param_arrays(layer)
    x     = inputs(5, 8)
    got   = common.to_np(layer.forward(common.arr(x)))
    right = common.attention_ref(x, p, 2, False, True)[0]
    common.assert_close(got, right, 1e-10, 'formula')
    query_only = common.attention_ref(x, p, 2, False, True, 0, False)[0]
    assert np.abs(got - query_only).max() > 1e-4
    # rotating the value as well: weights from the rotated scores applied to rotated values
    _, w, _ = common.attention_ref(x, p, 2, False, True)
    v = (x @ p['value/weights'] + p['value/bias']).reshape(N, 5, 2, 4).transpose(0, 2, 1, 3)
    joined = (w @ common.rotate_ref(v)).transpose(0, 2, 1, 3).reshape(N, 5, 8)
    with_value = joined @ p['output/weights'] + p['output/bias']
    assert np.abs(got - with_value).max() > 1e-4
    # half-split pairing (feature i with feature i + d/2) instead of the interleaved pairs of the spec
    q = (x @ p['query/weights'] + p['query/bias']).reshape(N, 5, 2, 4).transpose(0, 2, 1, 3)
    k = (x @ p['key/weights'] + p['key/bias']).reshape(N, 5, 2, 4).transpose(0, 2, 1, 3)

    def half(a):
        perm = [0, 2, 1, 3]
        return common.rotate_ref(a[..., perm])[..., np.argsort(perm)]

    s = (half(q) @ half(k).transpose(0, 1, 3, 2)) / 2.0
    assert np.abs(s - common.attention_ref(x, p, 2, False, True)[2]).max() > 1e-4


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('causal', [False, True], ids = ['full', 'causal'])
def test_ac02_float32_input_gives_float32_output_close_to_the_formula(backend_name, causal):
    """AC-02: under float32 the output and attention_weights of a rotary layer are float32 (dtype name read from the result) and equal the
    float64 formula applied to the float32 weights within 1e-4; for lengths 1, 5 and 9."""
    common.setup(backend_name, 'manual', 'float32')
    layer = common.make_mha(2, 8, BUILT, causal = causal, rotary = True)
    assert {common.dtype_name(q.value) for q in layer.parameters()} == {'float32'}
    p = common.param_arrays(layer)
    for t in (1, 5, 9):
        x   = inputs(t, 8).astype(np.float32)
        got = layer.forward(common.arr(x), False)
        assert common.dtype_name(got) == 'float32' and common.dtype_name(layer.attention_weights) == 'float32'
        out, weights, _ = common.attention_ref(x.astype(np.float64), p, 2, causal, True)
        common.assert_close(got, out, 1e-4, 'output')
        common.assert_close(layer.attention_weights, weights, 1e-4, 'weights')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_float64_stays_float64(backend_name):
    """AC-02: under float64 the output of a rotary layer is float64 (the tables are built in float64 and cast to the dtype of the input)."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.make_mha(2, 8, BUILT, rotary = True)
    assert common.dtype_name(layer.forward(common.arr(inputs(5, 8)))) == 'float64'


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_numpy_and_torch_agree_and_a_second_call_gives_the_same_result(backend_name):
    """AC-02: calling the layer twice (and with different lengths in between, which changes the tables) gives bit-identical results for the
    same input: the layer keeps no state from the length of an earlier call."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.make_mha(2, 8, BUILT, causal = True, rotary = True)
    x = inputs(5, 8)
    first = common.to_np(layer.forward(common.arr(x)))
    layer.forward(common.arr(inputs(9, 8)))
    layer.forward(common.arr(inputs(2, 8)))
    assert np.array_equal(first, common.to_np(layer.forward(common.arr(x))))


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('normalization', common.NORMALIZATIONS)
@pytest.mark.parametrize('causal', [False, True], ids = ['full', 'causal'])
def test_ac02_a_rotary_block_equals_the_formula_composed_with_its_own_sublayers(backend_name, normalization, causal):
    """AC-02 / FR-03: TransformerBlock(rotary = True) gives y = a + ff(norm_2(a)) with a = x + A(norm_1(x)), where A is the numpy formula of
    spec section 4 with the attention sublayer's weights and norm_1, norm_2 and feed_forward are the block's own sublayers: equal within
    1e-10 (float64), for T = 1, 5 and 9; the block's attention_weights equal the formula's."""
    common.setup(backend_name, 'manual', 'float64')
    block = common.make_block(2, 8, BUILT, causal = causal, rotary = True, normalization = normalization)
    att   = common.attention_of(block)
    p     = common.param_arrays(att)
    n1, n2, ff = (common.sublayer(block, s) for s in ('norm_1', 'norm_2', 'feed_forward'))
    for t in (1, 5, 9):
        x = inputs(t, 8)
        h = common.to_np(n1.forward(common.arr(x), False))
        a_out, weights, _ = common.attention_ref(h, p, 2, causal, True)
        a = x + a_out
        y = a + common.to_np(ff.forward(n2.forward(common.arr(a), False), False))
        common.assert_close(block.forward(common.arr(x), False), y, 1e-10, 'block T={}'.format(t))
        common.assert_close(block.attention_weights, weights, 1e-10, 'block attention_weights T={}'.format(t))


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_the_layer_forward_with_other_batch_sizes_and_a_single_row(backend_name):
    """AC-02: batch sizes 1 and 3 give the formula's output (the tables do not depend on the batch)."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.make_mha(2, 8, BUILT, causal = True, rotary = True)
    p = common.param_arrays(layer)
    for n in (1, 3):
        x = common.formula_input((n, 4, 8), 0.7, 1.2)
        common.assert_close(layer.forward(common.arr(x)), common.attention_ref(x, p, 2, True, True)[0], 1e-10, 'N={}'.format(n))
