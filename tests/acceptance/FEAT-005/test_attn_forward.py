# -*- coding: utf-8 -*-
"""FEAT-005 AC-05 (Attention forward), AC-06 (MultiHeadAttention forward) and the forward values of AC-10 are checked against the
plain-Python loop reference of f5common (max-shifted softmax over the allowed positions, math.fsum). The weights of every layer are
seeded numpy values (biases included), so no value comes from the library."""

import collections

import numpy as np
import pytest

import f5common as common

Case = collections.namedtuple('Case', 'd units n t make')

TOL = {'float64': 1e-10, 'float32': 1e-4}


def _random(seed, scale = 1.0):
    return lambda shape: common.gaussian(shape, seed, scale)


def _same_token(shape):
    n, t, d = shape
    return np.tile(common.gaussian((1, 1, d), 91), (n, t, 1))


CASES = {
    'base'             : Case(4, None, 2, 5, _random(81)),
    'T1'               : Case(4, None, 2, 1, _random(82)),
    'N1'               : Case(4, None, 1, 5, _random(83)),
    'D1'               : Case(1, None, 2, 5, _random(84)),
    'units-smaller'    : Case(6, 3, 2, 4, _random(85)),
    'units-larger'     : Case(3, 7, 2, 4, _random(86)),
    'identical-tokens' : Case(4, None, 2, 5, _same_token),
    'scaled-1000'      : Case(4, None, 2, 5, _random(87, 1000.0)),
    'zero-input'       : Case(4, None, 2, 5, lambda shape: np.zeros(shape)),
}

# the 1000-times scaled input is checked in float64 only: float32 would need a relative tolerance there (its finiteness is AC-11)
CASE_DTYPES = [(c, d) for c in CASES for d in common.DTYPES if not (c == 'scaled-1000' and d == 'float32')]
CASE_DTYPE_IDS = ['{}-{}'.format(c, d) for c, d in CASE_DTYPES]


def forward_and_reference(kind, layer, x, heads, causal, dtype):
    """ (output, attention weights, reference output, reference weights); the reference reads the layer's own parameters and the
    input rounded to the layer's dtype """
    x   = np.asarray(x).astype(dtype)
    out = common.forward_np(layer, x)
    w   = common.to_np(layer.attention_weights)
    y_ref, w_ref = common.ref_for(layer, kind, heads, causal).forward(x.astype(np.float64))
    return out, w, y_ref, w_ref


def check_masks_and_rows(w, causal, dtype):
    t = w.shape[-1]
    upper = np.triu(np.ones((t, t), dtype = bool), 1)
    if causal:
        assert np.all(w[..., upper] == 0.0), 'a masked attention weight is not exactly 0'
    assert np.all(w >= 0.0)
    assert np.allclose(w.sum(axis = -1).astype(np.float64), 1.0, rtol = 0.0, atol = 1e-12 if dtype == 'float64' else 1e-5)


# ------------------------------------------------------------------ AC-05

@pytest.mark.parametrize('causal', [False, True], ids = ['full', 'causal'])
@pytest.mark.parametrize('case, dtype', CASE_DTYPES, ids = CASE_DTYPE_IDS)
def test_ac05_attention_forward_equals_the_loop_reference(case, dtype, causal):
    """AC-05: Attention forward equals the Python-loop reference within 1e-10 (float64) / 1e-4 (float32), causal and not, for the cases of section 8 (T = 1, N = 1, D = 1, units smaller and larger than D, identical tokens, inputs scaled by 1000, zero input); attention_weights equals the reference weights within the same tolerance, rows sum to 1 (within 1e-12 in float64), masked entries are exactly 0."""
    c = CASES[case]
    common.setup('numpy', 'manual', dtype)
    layer = common.make_layer('attn', c.d, built_len = 6, units = c.units, causal = causal)
    x = c.make((c.n, c.t, c.d))
    out, w, y_ref, w_ref = forward_and_reference('attn', layer, x, 1, causal, dtype)
    d_out = c.units or c.d
    assert out.shape == (c.n, c.t, d_out) and w.shape == (c.n, c.t, c.t)
    assert out.dtype == np.dtype(dtype) and w.dtype == np.dtype(dtype)
    common.assert_close(out, y_ref, TOL[dtype], 'output')
    common.assert_close(w, w_ref, TOL[dtype], 'attention_weights')
    check_masks_and_rows(w, causal, dtype)


@pytest.mark.parametrize('causal', [False, True], ids = ['full', 'causal'])
def test_ac05_identical_tokens_give_equal_weights(causal):
    """AC-05 / section 8: with the same token at every position every allowed weight of row i is equal: 1 / (i + 1) when causal, 1 / T otherwise (within 1e-12)."""
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer('attn', 4, causal = causal)
    common.forward_np(layer, _same_token((2, 5, 4)))
    w = common.to_np(layer.attention_weights)
    want = np.zeros((5, 5))
    for i in range(5):
        for j in range(i + 1 if causal else 5):
            want[i, j] = 1.0 / (i + 1 if causal else 5)
    for n in range(2):
        common.assert_close(w[n], want, 1e-12, 'weights')


@pytest.mark.parametrize('causal', [False, True], ids = ['full', 'causal'])
def test_ac05_all_zero_query_and_key_weights_give_equal_weights(causal):
    """AC-05 / section 5: with all-zero query and key weights and biases every allowed weight in row i is 1 / (i + 1) (causal) or 1 / T, for random input and random value weights, and the output is the weighted mean of the value rows."""
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer('attn', 4, causal = causal)
    for p in layer.parameters():
        if common.short(p).startswith(('query', 'key')):
            p.value[...] = 0.0
    x = common.gaussian((2, 5, 4), 14)
    out = common.forward_np(layer, x)
    w   = common.to_np(layer.attention_weights)
    for i in range(5):
        k = i + 1 if causal else 5
        common.assert_close(w[:, i, :k], np.full((2, k), 1.0 / k), 1e-12, 'row {}'.format(i))
        assert np.all(w[:, i, k:] == 0.0)
    params = common.param_arrays(layer)
    v = common.dense_forward_ref(x, params['value/weights'], params['value/bias'])
    want = np.array([[[np.mean(v[n, :(i + 1 if causal else 5), f]) for f in range(4)] for i in range(5)] for n in range(2)])
    common.assert_close(out, want, 1e-12, 'output')


@pytest.mark.parametrize('dtype', common.DTYPES)
def test_ac05_causal_layer_with_one_position_gives_weights_of_one_and_the_value_projection(dtype):
    """AC-05 / section 5: a causal layer given T = 1 has attention_weights all ones (shape (N, 1, 1)) and y = V (the value projection of x)."""
    common.setup('numpy', 'manual', dtype)
    layer = common.make_layer('attn', 4, causal = True)
    x = common.gaussian((3, 1, 4), 15).astype(dtype)
    out = common.forward_np(layer, x)
    w   = common.to_np(layer.attention_weights)
    assert w.shape == (3, 1, 1) and np.all(w == 1.0)
    p = common.param_arrays(layer)
    common.assert_close(out, common.dense_forward_ref(x.astype(np.float64), p['value/weights'], p['value/bias']), TOL[dtype], 'y = V')


def test_ac05_the_values_of_a_hand_computed_case():
    """AC-05: Attention with D = 1, all kernels [[1]] and biases 0 on x = [1, 2]: non-causal y = [1 + sigmoid(1), 1 + sigmoid(2)] and weights [[1 - s(1), s(1)], [1 - s(2), s(2)]] (s = logistic function: s(1) = 0.7310585786300049, s(2) = 0.8807970779778823); causal y = [1, 1 + sigmoid(2)] and weights [[1, 0], [1 - s(2), s(2)]]."""
    s1, s2 = 0.7310585786300049, 0.8807970779778823
    for causal in (False, True):
        common.setup('numpy', 'manual', 'float64')
        layer = common.make_layer('attn', 1, built_len = 2, causal = causal)
        for p in layer.parameters():
            p.value[...] = 1.0 if p.name.endswith('weights') else 0.0
        out = common.forward_np(layer, np.array([[[1.0], [2.0]]]))
        w   = common.to_np(layer.attention_weights)
        if causal:
            common.assert_close(out, np.array([[[1.0], [1.0 + s2]]]), 1e-12, 'y')
            common.assert_close(w, np.array([[[1.0, 0.0], [1.0 - s2, s2]]]), 1e-12, 'weights')
        else:
            common.assert_close(out, np.array([[[1.0 + s1], [1.0 + s2]]]), 1e-12, 'y')
            common.assert_close(w, np.array([[[1.0 - s1, s1], [1.0 - s2, s2]]]), 1e-12, 'weights')


@pytest.mark.parametrize('kind', common.KINDS)
def test_ac05_a_second_forward_pass_replaces_the_attention_weights(kind):
    """AC-05 / section 8: after a forward pass with N = 2, T = 5 and another with N = 3, T = 2, attention_weights has the shape of the second pass ((3, 2, 2), or (3, h, 2, 2) for multi-head) and its values."""
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer(kind, 4, heads = 2)
    common.forward_np(layer, common.gaussian((2, 5, 4), 1))
    first = common.to_np(layer.attention_weights)
    x = common.gaussian((3, 2, 4), 2)
    common.forward_np(layer, x)
    w = common.to_np(layer.attention_weights)
    assert first.shape == ((2, 5, 5) if kind == 'attn' else (2, 2, 5, 5))
    assert w.shape == ((3, 2, 2) if kind == 'attn' else (3, 2, 2, 2))
    common.assert_close(w, common.ref_for(layer, kind, 2, False).forward(x)[1], 1e-10, 'weights')


def test_ac05_attention_weights_is_a_snapshot_not_an_alias_of_a_later_pass():
    """AC-05: the array kept from the first forward pass is not changed by the second pass (the layer replaces the attribute)."""
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer('attn', 4)
    common.forward_np(layer, common.gaussian((2, 5, 4), 1))
    first = layer.attention_weights
    keep  = common.to_np(first)
    common.forward_np(layer, common.gaussian((2, 5, 4), 2))
    assert np.array_equal(common.to_np(first), keep)


# ------------------------------------------------------------------ AC-06

HEADS_D8 = [1, 2, 4, 8]


@pytest.mark.parametrize('causal', [False, True], ids = ['full', 'causal'])
@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('heads', HEADS_D8)
def test_ac06_multi_head_forward_equals_the_loop_reference(heads, dtype, causal):
    """AC-06: MultiHeadAttention (D = 8, num_heads 1, 2, 4, 8 = D) forward equals the per-head loop reference followed by the output projection within 1e-10 (float64) / 1e-4 (float32), causal and not; attention_weights has shape (N, h, T, T) and equals the reference per head, rows sum to 1, masked entries are exactly 0."""
    common.setup('numpy', 'manual', dtype)
    layer = common.make_layer('mha', 8, built_len = 6, heads = heads, causal = causal)
    x = common.gaussian((2, 5, 8), 21)
    out, w, y_ref, w_ref = forward_and_reference('mha', layer, x, heads, causal, dtype)
    assert out.shape == (2, 5, 8) and w.shape == (2, heads, 5, 5)
    assert out.dtype == np.dtype(dtype) and w.dtype == np.dtype(dtype)
    common.assert_close(out, y_ref, TOL[dtype], 'output')
    common.assert_close(w, w_ref, TOL[dtype], 'attention_weights')
    check_masks_and_rows(w, causal, dtype)


@pytest.mark.parametrize('causal', [False, True], ids = ['full', 'causal'])
@pytest.mark.parametrize('case', ['T1', 'N1', 'zero-input', 'identical-tokens', 'scaled-1000'])
def test_ac06_multi_head_forward_on_the_edge_cases(case, causal):
    """AC-06 / section 8: MultiHeadAttention(2) with D = 4 on T = 1, N = 1, zero input, identical tokens and inputs scaled by 1000 equals the loop reference within 1e-10 (float64)."""
    c = CASES[case]
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer('mha', c.d, heads = 2, causal = causal)
    x = c.make((c.n, c.t, c.d))
    out, w, y_ref, w_ref = forward_and_reference('mha', layer, x, 2, causal, 'float64')
    common.assert_close(out, y_ref, 1e-10, 'output')
    common.assert_close(w, w_ref, 1e-10, 'attention_weights')
    check_masks_and_rows(w, causal, 'float64')


def test_ac06_the_head_order_is_by_contiguous_blocks_of_features():
    """AC-06 / section 4: head k uses features k * d .. (k + 1) * d - 1: with the query and key kernels of head 1 zeroed (D = 4, two heads) head 1 has equal weights 1 / T while head 0 does not."""
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer('mha', 4, heads = 2)
    for p in layer.parameters():
        if common.short(p) in ('query/weights', 'key/weights'):
            a = common.to_np(p.value)
            a[:, 2:] = 0.0
            p.value[...] = a
        if common.short(p) in ('query/bias', 'key/bias'):
            a = common.to_np(p.value)
            a[:, 2:] = 0.0
            p.value[...] = a
    x = common.gaussian((2, 5, 4), 22)
    common.forward_np(layer, x)
    w = common.to_np(layer.attention_weights)
    common.assert_close(w[:, 1], np.full((2, 5, 5), 0.2), 1e-12, 'head 1')
    assert np.max(np.abs(w[:, 0] - 0.2)) > 1e-3
    common.assert_close(w, common.ref_for(layer, 'mha', 2, False).forward(x)[1], 1e-10, 'reference')


def test_ac06_the_causal_layer_with_one_position_gives_weights_of_one_and_output_of_value():
    """AC-06 / section 5: a causal multi-head layer given T = 1 has attention_weights all ones and y = output(V) (value projection, then output projection)."""
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer('mha', 4, heads = 2, causal = True)
    x = common.gaussian((3, 1, 4), 23)
    out = common.forward_np(layer, x)
    w = common.to_np(layer.attention_weights)
    assert w.shape == (3, 2, 1, 1) and np.all(w == 1.0)
    p = common.param_arrays(layer)
    v = common.dense_forward_ref(x, p['value/weights'], p['value/bias'])
    common.assert_close(out, common.dense_forward_ref(v, p['output/weights'], p['output/bias']), 1e-10, 'y')


@pytest.mark.parametrize('causal', [False, True], ids = ['full', 'causal'])
def test_ac06_with_one_head_it_equals_attention_followed_by_dense(causal):
    """AC-06: MultiHeadAttention(1) equals an Attention layer followed by a Dense layer given the same weights (query, key, value kernels and biases from the Attention layer, output from the Dense layer) within 1e-12; the attention weights are the Attention layer's with an added head axis."""
    from ztlearn.dl.layers import Dense
    common.setup('numpy', 'manual', 'float64')
    attn = common.make_layer('attn', 4, causal = causal, seed = 31)
    proj = Dense(4)
    proj.weight_initializer = 'he_uniform'
    proj.name = 'output'
    proj.build((6, 4))
    common.seed_layer(proj, 32)
    mha = common.make_layer('mha', 4, heads = 1, causal = causal, seed = 99)
    source = {common.short(p): p for p in attn.parameters()}
    source['output/weights'], source['output/bias'] = proj.weights, proj.bias
    for p in mha.parameters():
        p.value[...] = source[common.short(p)].value
    x = common.gaussian((2, 5, 4), 24)
    want = common.to_np(proj.forward(attn.forward(common.as_input(x), True), True))
    out  = common.forward_np(mha, x)
    common.assert_close(out, want, 1e-12, 'output')
    common.assert_close(common.to_np(mha.attention_weights), common.to_np(attn.attention_weights)[:, None], 1e-12, 'weights')
