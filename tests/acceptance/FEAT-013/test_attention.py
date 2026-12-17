# -*- coding: utf-8 -*-
"""FEAT-013 AC-02: incremental attention. For a causal MultiHeadAttention (rotary off and on) the outputs of incremental passes over every cut
of spec section 8 equal the corresponding rows of one full pass of the same layer (spec FR-02) within 1e-10 (float64), on both backends;
attention_weights of an incremental pass of t new positions after L seen ones equal the rows L .. L + t - 1 and the columns 0 .. L + t - 1 of
the weights of the full pass (shape (N, h, t, L + t)); float32 within 1e-4. The full pass is the layer's own output with the mode off (it
was verified by FEAT-005 and FEAT-012). Also: the non-causal layer attends to all cached positions; the cached values are kept out of any
gradient; the mode off after stop_cache() is the full pass of a fresh layer; the layer is usable again after start_cache() twice."""

import numpy as np
import pytest

import f13common as common

ATOL64, ATOL32 = 1e-10, 1e-4
T = common.CUT_TOTAL


def full_pass(layer, x):
    """ output and attention weights (numpy) of the whole sequence with the mode off """
    out = common.to_np(layer.forward(x, False))
    return out, common.to_np(layer.attention_weights)


@pytest.mark.parametrize('cut', list(common.CUTS), ids = list(common.CUTS))
@pytest.mark.parametrize('shape', common.MHA_SHAPES, ids = common.MHA_IDS)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_incremental_outputs_and_weights_equal_the_rows_of_the_full_pass(backend_name, shape, cut):
    """AC-02 / FR-02: for head counts and sizes (1 head size 4, 2 heads sizes 4 and 6, 4 heads size 4, 3 heads size 4, 2 heads of odd size 3
    without rotary), rotary off and on, every cut of 7 positions (at once, one by one, 2+3+2, 1+6, 2+5, 3+1+3), float64 on both backends:
    each incremental output equals the rows of the full causal pass within 1e-10, attention_weights has the shape (N, h, t, L + t) and
    equals the full weights at those rows and the columns 0 .. L + t - 1, and cached_length is L + t after each piece."""
    heads, dim, rotary = shape
    common.setup(backend_name, 'manual', 'float64')
    layer = common.make_mha(heads, dim, causal = True, rotary = rotary)
    x = common.arr(common.formula_input((2, T, dim), 0.3, 1.5))
    want, want_w = full_pass(layer, x)
    layer.start_cache()
    seen = 0
    for piece in common.CUTS[cut]:
        out = layer.forward(x[:, seen:seen + piece], False)
        common.assert_close(out, want[:, seen:seen + piece], ATOL64, 'output at {}'.format(seen))
        got_w = common.to_np(layer.attention_weights)
        assert got_w.shape == (2, heads, piece, seen + piece), got_w.shape
        common.assert_close(got_w, want_w[:, :, seen:seen + piece, :seen + piece], ATOL64, 'weights at {}'.format(seen))
        seen += piece
        assert layer.cached_length == seen
    layer.stop_cache()
    assert layer.cached_length is None


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('rotary', [False, True], ids = ['plain', 'rotary'])
@pytest.mark.parametrize('batch', [1, 4])
def test_ac02_batch_sizes_one_and_more(backend_name, rotary, batch):
    """AC-02 / section 8: batch sizes 1 and 4, 2 heads of size 4, cut 3 + 1 + 3: the incremental outputs equal the full pass within 1e-10."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.make_mha(2, 8, causal = True, rotary = rotary, seed = 3)
    x = common.arr(common.formula_input((batch, T, 8), 1.0, 1.2))
    want, _ = full_pass(layer, x)
    layer.start_cache()
    seen = 0
    for piece in (3, 1, 3):
        common.assert_close(layer.forward(x[:, seen:seen + piece], False), want[:, seen:seen + piece], ATOL64, 'output')
        seen += piece


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('rotary', [False, True], ids = ['plain', 'rotary'])
def test_ac02_seeded_random_weights_and_a_long_sequence(backend_name, rotary):
    """AC-02: 3 heads of size 4 with seeded random weights (scale 0.5), a sequence of 15 positions cut 1 + 4 + 1 + 9, built for length 6:
    outputs and weights equal the full pass within 1e-10 (any length works)."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.make_mha(3, 12, causal = True, rotary = rotary, seed = 9)
    x = common.arr(np.random.RandomState(4).randn(2, 15, 12))
    want, want_w = full_pass(layer, x)
    layer.start_cache()
    seen = 0
    for piece in (1, 4, 1, 9):
        out = layer.forward(x[:, seen:seen + piece], False)
        common.assert_close(out, want[:, seen:seen + piece], ATOL64, 'output at {}'.format(seen))
        common.assert_close(layer.attention_weights, want_w[:, :, seen:seen + piece, :seen + piece], ATOL64, 'weights at {}'.format(seen))
        seen += piece


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('rotary', [False, True], ids = ['plain', 'rotary'])
def test_ac02_float32_within_1e_4_and_the_dtype_stays(backend_name, rotary):
    """AC-02: in float32 the incremental outputs and weights equal the full pass within 1e-4 for the cuts of one by one and 2 + 5, and the
    output dtype is float32."""
    common.setup(backend_name, 'manual', 'float32')
    layer = common.make_mha(2, 8, causal = True, rotary = rotary, seed = 6)
    x = common.arr(np.random.RandomState(8).randn(2, T, 8))
    want, want_w = full_pass(layer, x)
    for cut in ([1] * T, [2, 5]):
        layer.start_cache()
        seen = 0
        for piece in cut:
            out = layer.forward(x[:, seen:seen + piece], False)
            assert common.dtype_name(out) == 'float32'
            common.assert_close(out, want[:, seen:seen + piece], ATOL32, 'output')
            common.assert_close(layer.attention_weights, want_w[:, :, seen:seen + piece, :seen + piece], ATOL32, 'weights')
            seen += piece
        layer.stop_cache()


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_masked_columns_of_the_full_weights_are_zero_so_the_comparison_is_complete(backend_name):
    """AC-02 (control): in the full causal pass the weights after column L + i are exactly 0 at row L + i; so the incremental weights,
    which have no such columns, describe all of the nonzero weights of those rows (their row sums are 1)."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.make_mha(2, 8, causal = True, rotary = True)
    x = common.arr(common.formula_input((2, T, 8), 0.3))
    _, want_w = full_pass(layer, x)
    assert np.all(np.triu(want_w[0, 0], 1) == 0.0)
    layer.start_cache()
    layer.forward(x[:, :3], False)
    layer.forward(x[:, 3:5], False)
    w = common.to_np(layer.attention_weights)
    assert w.shape == (2, 2, 2, 5)
    assert np.allclose(w.sum(axis = -1), 1.0, atol = 1e-12)
    assert np.all(w[:, :, 0, 4] == 0.0)    # position 3 does not see position 4


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('rotary', [False, True], ids = ['plain', 'rotary'])
@pytest.mark.parametrize('cut', [[7], [1] * 7, [3, 4]], ids = ['whole', 'singles', 'three_four'])
def test_ac02_the_non_causal_layer_attends_to_every_cached_position(backend_name, rotary, cut):
    """AC-02 / section 4: with causal = False the query of a new position attends to all L + t cached positions: the output and the weights
    (N, h, t, L + t) of a piece equal the last t rows of the non-causal full pass over the first L + t positions."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.make_mha(2, 8, causal = False, rotary = rotary)
    x = common.arr(common.formula_input((2, T, 8), 0.7))
    layer.start_cache()
    seen = 0
    for piece in cut:
        out = common.to_np(layer.forward(x[:, seen:seen + piece], False))
        got_w = common.to_np(layer.attention_weights)
        assert got_w.shape == (2, 2, piece, seen + piece)
        layer.stop_cache()
        prefix, prefix_w = full_pass(layer, x[:, :seen + piece])
        common.assert_close(out, prefix[:, seen:], ATOL64, 'output')
        common.assert_close(got_w, prefix_w[:, :, seen:, :], ATOL64, 'weights')
        layer.start_cache()
        layer.forward(x[:, :seen + piece], False)        # the same cache again, in one piece
        seen += piece


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_stop_cache_then_the_full_pass_is_that_of_a_fresh_layer(backend_name):
    """AC-02 / section 5: after start_cache(), some pieces and stop_cache(), a forward over the 5 positions gives exactly (within 1e-12) the
    full pass of a fresh layer with the same weights, cached_length is None and attention_weights is (N, h, 5, 5)."""
    common.setup(backend_name, 'manual', 'float64')
    layer, fresh = common.make_mha(2, 8, rotary = True), common.make_mha(2, 8, rotary = True)
    x = common.arr(common.formula_input((2, 5, 8), 0.2))
    layer.start_cache()
    layer.forward(x[:, :4], False)
    layer.forward(x[:, 4:], False)
    layer.stop_cache()
    assert layer.cached_length is None
    out = layer.forward(x, False)
    ref = fresh.forward(x, False)
    common.assert_close(out, common.to_np(ref), 1e-12, 'output')
    assert common.to_np(layer.attention_weights).shape == (2, 2, 5, 5)
    common.assert_close(layer.attention_weights, common.to_np(fresh.attention_weights), 1e-12, 'weights')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_start_cache_twice_drops_the_cached_keys(backend_name):
    """AC-02 / section 8: after start_cache(), 3 positions and a second start_cache(), a piece of the first 2 positions gives the first
    2 rows of the full pass (nothing of the earlier 3 positions is attended to) and cached_length is 2."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.make_mha(2, 8, rotary = True)
    x = common.arr(common.formula_input((2, 6, 8), 0.9))
    want, _ = full_pass(layer, x)
    other = common.arr(common.formula_input((2, 3, 8), 4.0, 3.0))
    layer.start_cache()
    layer.forward(other, False)
    layer.start_cache()
    out = layer.forward(x[:, :2], False)
    common.assert_close(out, want[:, :2], ATOL64, 'output')
    assert layer.cached_length == 2
    common.assert_close(layer.forward(x[:, 2:6], False), want[:, 2:6], ATOL64, 'output')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_a_new_start_after_stop_does_not_see_the_old_batch_size(backend_name):
    """AC-02 / section 4: the batch size is fixed from the first piece after start_cache() until stop_cache(); after stop_cache() and a new
    start_cache() another batch size is accepted and gives the full pass for it."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.make_mha(2, 8, rotary = True)
    a = common.arr(common.formula_input((3, 4, 8), 0.1))
    b = common.arr(common.formula_input((5, 4, 8), 0.6))
    want_b, _ = full_pass(layer, b)
    layer.start_cache()
    layer.forward(a[:, :2], False)
    layer.stop_cache()
    layer.start_cache()
    common.assert_close(layer.forward(b[:, :1], False), want_b[:, :1], ATOL64, 'output')
    common.assert_close(layer.forward(b[:, 1:], False), want_b[:, 1:], ATOL64, 'output')


FULL_PASS_ATTRIBUTES = {'query', 'key', 'value', 'weights', 'attention_weights', 'cos', 'sin'}   # set by a full pass of FEAT-005 / FEAT-012


def new_attributes(layer, before_keys):
    """ the attributes of the layer that a full pass does not set: those present only because of the mode (or declared at construction
    for it), with their values """
    return {k: v for k, v in vars(layer).items() if k not in FULL_PASS_ATTRIBUTES}


def traced(value, backend_name):
    """ True when the value (or a tensor in a list, tuple or dict of depth one) is traced by the tape or by torch.autograd """
    items = list(value.values()) if isinstance(value, dict) else list(value) if isinstance(value, (list, tuple)) else [value]
    for v in items:
        if backend_name == 'numpy':
            from ztlearn import autodiff
            if isinstance(v, autodiff.Variable):
                return True
        elif hasattr(v, 'requires_grad') and (v.requires_grad or v.grad_fn is not None):
            return True
    return False


@pytest.mark.parametrize('rotary', [False, True], ids = ['plain', 'rotary'])
def test_ac02_the_cached_arrays_are_kept_out_of_the_tape_on_numpy(rotary):
    """AC-02 / section 4 (B.detach): when the incremental passes run inside autodiff.record (numpy tape, inputs as Variables), every
    attribute of the layer other than those a full pass sets (query, key, value, weights, attention_weights, cos, sin) is not an autodiff
    Variable, also inside a list, tuple or dict."""
    from ztlearn import autodiff
    common.setup('numpy', 'auto', 'float64')
    layer  = common.make_mha(2, 8, rotary = rotary)
    x      = common.formula_input((2, 5, 8), 0.4)
    layer.forward(common.arr(x), False)
    before = set(vars(layer))
    params = layer.parameters()
    layer.start_cache()
    with autodiff.record(params):
        for lo, hi in ((0, 2), (2, 3), (3, 5)):
            layer.forward(autodiff.Variable(np.array(x[:, lo:hi], copy = True)), False)
    found = new_attributes(layer, before)
    bad = [k for k, v in found.items() if traced(v, 'numpy')]
    assert bad == [], bad
    layer.stop_cache()


@pytest.mark.parametrize('rotary', [False, True], ids = ['plain', 'rotary'])
def test_ac02_the_cached_arrays_are_kept_out_of_autograd_on_torch(rotary):
    """AC-02 / section 4 (B.detach): on torch with parameters that require gradients, every attribute the layer holds only because of the
    mode (not present after a full pass) is a tensor (or a list / dict of tensors) with requires_grad False and no grad_fn."""
    common.setup('torch', 'auto', 'float64')
    layer  = common.make_mha(2, 8, rotary = rotary)
    x      = common.arr(common.formula_input((2, 5, 8), 0.4))
    layer.forward(x, False)
    before = set(vars(layer))
    for p in layer.parameters():
        p.value = p.value.detach().clone().requires_grad_(True)
    layer.start_cache()
    for lo, hi in ((0, 2), (2, 3), (3, 5)):
        layer.forward(x[:, lo:hi], False)
    found = new_attributes(layer, before)
    bad = [k for k, v in found.items() if traced(v, 'torch')]
    assert bad == [], bad
    layer.stop_cache()
    for p in layer.parameters():
        p.value = p.value.detach()
