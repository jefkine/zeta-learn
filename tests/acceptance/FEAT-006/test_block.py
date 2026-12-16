# -*- coding: utf-8 -*-
"""FEAT-006 AC-05 (TransformerBlock forward against the reference composition and a full Python-loop reference, the zero-weights identity,
attention_weights), AC-06 (hand-written backward against central differences, frozen, two blocks in a row), AC-07 (dropout) and the
TransformerBlock part of AC-10 (sequence lengths 1, 3 and 9 on a block built with 6)."""

import numpy as np
import pytest

import f6common as common

TOL = {'float64': 1e-10, 'float32': 1e-4}
D   = 4

# (normalization kind of f6common.construct, causal)
VARIANTS    = [('block', False), ('block', True), ('rms', False), ('rms', True)]
VARIANT_IDS = ['layer-full', 'layer-causal', 'rms-full', 'rms-causal']


def norm_of(kind):
    return 'rms' if kind == 'rms' else 'layer'


def make_block(kind, causal, heads = 2, units = 6, activation = 'gelu', dropout = 0.0, built_len = 6, seed = 7, name = 'lyr'):
    """ TransformerBlock of the given normalization; `causal` is applied through the 'causal' kind (layer norm) or built here for rms """
    from ztlearn.dl.layers import TransformerBlock
    layer = TransformerBlock(heads, units = units, activation = activation, dropout = dropout, causal = causal, normalization = norm_of(kind))
    layer.name = name
    layer.build((built_len, D))
    common.seed_layer(layer, seed)
    return layer


def reference(layer, x, kind, causal, heads = 2, activation = 'gelu', masks = None):
    return common.composition(common.param_arrays(layer), x, heads, causal, norm_of(kind), activation, masks)


# ------------------------------------------------------------------ AC-05

@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('heads', [1, 2, D])
@pytest.mark.parametrize('kind, causal', VARIANTS, ids = VARIANT_IDS)
def test_ac05_forward_equals_the_reference_composition(kind, causal, heads, dtype):
    """AC-05: forward (training = False) equals the composition of section 4 written out with separately built LayerNormalization or RMSNorm, MultiHeadAttention, Dense and Activation layers given the same weights, within 1e-10 (float64) and 1e-4 (float32), for both normalisations, causal and not, num_heads in {1, 2, D}."""
    common.setup('numpy', 'manual', dtype)
    layer = make_block(kind, causal, heads)
    x   = common.gaussian((2, 5, D), 11 + heads)
    out = common.forward_np(layer, x, False)
    ref = reference(layer, x.astype(dtype), kind, causal, heads)
    assert out.dtype.name == dtype and out.shape == (2, 5, D)
    common.assert_close(out, ref, TOL[dtype], 'forward')


@pytest.mark.parametrize('kind, causal', VARIANTS, ids = VARIANT_IDS)
def test_ac05_forward_equals_a_full_python_loop_reference(kind, causal):
    """AC-05: on a small case (N = 1, T = 3, D = 4) the block equals the full Python-loop reference (math.erf gelu, fsum products, loop layer norm / rms norm, loop attention) within 1e-10, and the loop reference and the composition agree (control of the reference)."""
    common.setup('numpy', 'manual', 'float64')
    layer = make_block(kind, causal, 2, units = 5)
    x = common.gaussian((1, 3, D), 17)
    p = common.param_arrays(layer)
    loop = common.loop_block(p, x, 2, causal, norm_of(kind), 'gelu')
    common.assert_close(common.forward_np(layer, x, False), loop, 1e-10, 'block vs loop reference')
    common.assert_close(reference(layer, x, kind, causal, 2), loop, 1e-10, 'composition vs loop reference')


@pytest.mark.parametrize('activation', common.ACTIVATIONS)
def test_ac05_every_activation_is_used_in_the_feed_forward_network(activation):
    """AC-05: TransformerBlock(2, activation = <name>) equals the loop reference with that activation (gelu, relu, silu, tanh) within 1e-10."""
    common.setup('numpy', 'manual', 'float64')
    layer = make_block('block', False, 2, activation = activation)
    x = common.gaussian((2, 3, D), 19)
    common.assert_close(common.forward_np(layer, x, False),
                        common.loop_block(common.param_arrays(layer), x, 2, False, 'layer', activation), 1e-10, activation)


@pytest.mark.parametrize('kind, causal', VARIANTS, ids = VARIANT_IDS)
def test_ac05_with_the_two_output_projections_zero_the_block_is_the_identity(kind, causal):
    """AC-05 / section 5: a block whose attention/output and feed_forward/output weights and biases are all zero returns y == x exactly (bit for bit), whatever the other weights."""
    common.setup('numpy', 'manual', 'float64')
    layer = make_block(kind, causal)
    for p in layer.parameters():
        if p.name.startswith('lyr/attention/output/') or p.name.startswith('lyr/feed_forward/output/'):
            p.value[...] = 0.0
    x = common.gaussian((2, 5, D), 23)
    assert np.array_equal(common.forward_np(layer, x, False), x)


def test_ac05_attention_weights_equal_those_of_the_attention_sublayer():
    """AC-05 / FR-07: attention_weights is None before a forward pass; afterwards it is the attention_weights of the 'attention' sublayer (same values), of shape (N, h, T, T), and equals the loop weights of the attention on norm_1(x) within 1e-10."""
    common.setup('numpy', 'manual', 'float64')
    layer = make_block('block', True, 2)
    assert layer.attention_weights is None
    x = common.gaussian((3, 5, D), 29)
    common.forward_np(layer, x, False)
    attention = [s for s in layer.sublayers() if s.name == 'lyr/attention'][0]
    w = common.to_np(layer.attention_weights)
    assert w.shape == (3, 2, 5, 5)
    assert np.array_equal(w, common.to_np(attention.attention_weights))
    p = common.param_arrays(layer)
    _, ref = common.mha_ref(common.norm_ref(x, p, 'norm_1/', 'layer'), p, 'attention/', 2, True)
    common.assert_close(w, ref, 1e-10, 'attention weights')
    assert np.all(w[..., np.triu(np.ones((5, 5), dtype = bool), 1)] == 0.0)


@pytest.mark.parametrize('kind, causal', VARIANTS, ids = VARIANT_IDS)
def test_ac05_the_training_flag_has_no_effect_without_dropout(kind, causal):
    """AC-05 / section 8: with dropout = 0.0 forward gives bit-identical values for training = True and training = False."""
    common.setup('numpy', 'manual', 'float64')
    layer = make_block(kind, causal)
    x = common.gaussian((2, 5, D), 31)
    assert np.array_equal(common.forward_np(layer, x, True), common.forward_np(layer, x, False))


def test_ac05_a_batch_of_one_and_a_sequence_of_one_position():
    """AC-05 / section 8: N = 1 and T = 1 give the reference values (num_heads 1 and D)."""
    common.setup('numpy', 'manual', 'float64')
    for heads in (1, D):
        layer = make_block('block', False, heads)
        for shape in ((1, 4, D), (3, 1, D), (1, 1, D)):
            x = common.gaussian(shape, 33)
            common.assert_close(common.forward_np(layer, x, False), reference(layer, x, 'block', False, heads), 1e-10, str(shape))


# ------------------------------------------------------------------ AC-06

@pytest.mark.parametrize('kind, causal', VARIANTS, ids = VARIANT_IDS)
def test_ac06_backward_equals_central_differences(kind, causal):
    """AC-06: manual-mode float64 backward: the returned gradient and every parameter gradient (16 for layer norm, 14 for rms) of sum(forward(x) * R) agree with central differences within 1e-6, for both normalisations, causal and not."""
    common.setup('numpy', 'manual', 'float64')
    layer = make_block(kind, causal)
    x, r = common.gaussian((2, 3, D), 41), common.gaussian((2, 3, D), 42)
    _, dx, pg = common.manual_pass(layer, x, r)
    assert len(pg) == (14 if kind == 'rms' else 16) and all(g is not None for g in pg.values())
    common.fd_check(layer, x, r, dx, pg)


@pytest.mark.parametrize('heads', [1, D])
def test_ac06_backward_with_one_head_and_with_one_head_per_feature(heads):
    """AC-06: the same central-difference check for num_heads 1 and D (causal, layer norm)."""
    common.setup('numpy', 'manual', 'float64')
    layer = make_block('block', True, heads)
    x, r = common.gaussian((2, 3, D), 43), common.gaussian((2, 3, D), 44)
    _, dx, pg = common.manual_pass(layer, x, r)
    common.fd_check(layer, x, r, dx, pg)


@pytest.mark.parametrize('activation', ['relu', 'silu', 'tanh'])
def test_ac06_backward_with_other_activations(activation):
    """AC-06: the central-difference check with relu, silu and tanh in the feed-forward network."""
    common.setup('numpy', 'manual', 'float64')
    layer = make_block('block', False, 2, activation = activation)
    x, r = common.gaussian((2, 3, D), 45), common.gaussian((2, 3, D), 46)
    _, dx, pg = common.manual_pass(layer, x, r)
    common.fd_check(layer, x, r, dx, pg)


def test_ac06_backward_follows_the_formula_of_section_4():
    """AC-06 / section 4: the returned gradient is g_a + norm_1.backward(attention.backward(g_a)) with g_a = g + norm_2.backward(feed_forward.backward(g)): recomputed from separately built copies of the sublayers (the sublayers' own backward passes are pinned by FEAT-003, FEAT-005 and AC-04) it equals the block's within 1e-10, and so do the parameter gradients of each sublayer."""
    common.setup('numpy', 'manual', 'float64')
    layer = make_block('block', True, 2)
    x, g = common.gaussian((2, 3, D), 47), common.gaussian((2, 3, D), 48)
    _, dx, pg = common.manual_pass(layer, x, g)
    subs = {s.name.split('/')[-1]: s for s in layer.sublayers()}
    # the same sublayer objects, driven by hand: forward in the order of section 4, then the backward chain of section 4
    xb = common.as_input(x)
    h  = subs['attention'].forward(subs['norm_1'].forward(xb, True), True)
    a  = xb + h
    subs['feed_forward'].forward(subs['norm_2'].forward(a, True), True)
    for p in layer.parameters():
        p.grad = None
    gb  = common.as_input(g)
    g_a = gb + subs['norm_2'].backward(subs['feed_forward'].backward(gb))
    out = g_a + subs['norm_1'].backward(subs['attention'].backward(g_a))
    common.assert_close(dx, common.to_np(out), 1e-10, 'returned gradient')
    for k, v in common.grad_arrays(layer).items():
        common.assert_close(pg[k], v, 1e-10, k)


@pytest.mark.parametrize('kind, causal', [('block', False), ('rms', True)], ids = ['layer-full', 'rms-causal'])
def test_ac06_frozen_block_returns_the_input_gradient_and_no_descendant_has_a_parameter_gradient(kind, causal):
    """AC-06 / section 8: a frozen block returns the same input gradient as a trainable one within 1e-12 and no parameter of any descendant has a gradient; the trainable block has a gradient for every parameter; the flag reaches every descendant layer and parameter."""
    common.setup('numpy', 'manual', 'float64')
    live, frozen = make_block(kind, causal, seed = 3), make_block(kind, causal, seed = 3)
    frozen.trainable = False
    assert all(s.trainable is False for s in frozen.iter_layers()) and all(p.trainable is False for p in frozen.parameters())
    x, r = common.gaussian((2, 3, D), 51), common.gaussian((2, 3, D), 52)
    _, dx_live, pg_live = common.manual_pass(live, x, r)
    _, dx_frozen, pg_frozen = common.manual_pass(frozen, x, r)
    common.assert_close(dx_frozen, dx_live, 1e-12, 'dx')
    assert all(g is None for g in pg_frozen.values()), [k for k, g in pg_frozen.items() if g is not None]
    assert all(g is not None for g in pg_live.values())
    assert not np.allclose(dx_live, 0.0)


def test_ac06_gradients_are_set_not_added():
    """AC-06: two forward / backward passes on the same data give the same parameter gradients."""
    common.setup('numpy', 'manual', 'float64')
    layer = make_block('block', True)
    x, r = common.gaussian((2, 3, D), 1), common.gaussian((2, 3, D), 2)
    _, _, first = common.manual_pass(layer, x, r)
    first = {k: v.copy() for k, v in first.items()}
    layer.forward(common.as_input(x), True)
    layer.backward(common.as_input(r))
    for k, v in common.grad_arrays(layer).items():
        common.assert_close(v, first[k], 1e-12, k)


def test_ac06_two_blocks_in_a_row_equal_central_differences():
    """AC-06 / section 8: two blocks in a row (the first causal with layer norm, the second not with rms): the gradient returned by the second block's backward passed to the first, and the parameter gradients of both, agree with central differences of the composed forward within 1e-6."""
    common.setup('numpy', 'manual', 'float64')
    first, second = make_block('block', True, seed = 3, name = 'b1'), make_block('rms', False, seed = 5, name = 'b2')
    x, r = common.gaussian((2, 3, D), 53), common.gaussian((2, 3, D), 54)
    for p in first.parameters() + second.parameters():
        p.grad = None
    second_in = first.forward(common.as_input(x), True)
    second.forward(second_in, True)
    dx = common.to_np(first.backward(second.backward(common.as_input(r))))
    grads = {p.name: common.to_np(p.grad) for p in first.parameters() + second.parameters()}
    f = lambda v: float(np.sum(common.to_np(second.forward(first.forward(common.as_input(v), True), True)) * r))
    common.assert_close(dx, common.fd_grad(f, x), 1e-6, 'dx')
    for p in first.parameters() + second.parameters():
        original = common.to_np(p.value)

        def probe(v, p = p):
            p.value[...] = v
            return f(x)

        num = common.fd_grad(probe, original)
        p.value[...] = original
        common.assert_close(grads[p.name], num, 1e-6, p.name)


# ------------------------------------------------------------------ AC-07

PROB = 0.4


def drawn(block, x):
    out =common.to_np(block.forward(common.as_input(x), True))
    return out, common.masks_of(block)


@pytest.mark.parametrize('kind, causal', [('block', False), ('rms', True)], ids = ['layer-full', 'rms-causal'])
def test_ac07_training_forward_equals_the_composition_with_the_masks_the_dropout_sublayers_drew(kind, causal):
    """AC-07: with dropout = 0.4 and training = True the forward value equals the reference composition that uses the masks read from the two Dropout sublayers (h * mask) within 1e-10; the masks have the shape (N, T, D), hold only 0 and 1 / (1 - 0.4), contain zeros, and the two masks differ."""
    common.setup('numpy', 'manual', 'float64', seed = 5)
    layer = make_block(kind, causal, dropout = PROB)
    x = common.gaussian((3, 4, D), 61)
    out, masks = drawn(layer, x)
    for m in masks:
        assert m.shape == (3, 4, D)
        assert set(np.unique(np.round(m, 12))) <= {0.0, round(1.0 / (1.0 - PROB), 12)} and np.any(m == 0.0) and np.any(m != 0.0)
    assert not np.array_equal(masks[0], masks[1])
    common.assert_close(out, reference(layer, x, kind, causal, masks = masks), 1e-10, 'masked forward')


def test_ac07_the_masked_forward_differs_from_the_unmasked_one():
    """AC-07 (control): the training = True value differs from the training = False value (the masks act)."""
    common.setup('numpy', 'manual', 'float64', seed = 5)
    layer = make_block('block', False, dropout = PROB)
    x = common.gaussian((3, 4, D), 61)
    out, _ = drawn(layer, x)
    assert np.max(np.abs(out - common.forward_np(layer, x, False))) > 1e-3


@pytest.mark.parametrize('kind, causal', [('block', False), ('rms', True)], ids = ['layer-full', 'rms-causal'])
def test_ac07_manual_gradients_equal_central_differences_of_the_masked_composition(kind, causal):
    """AC-07: with training = True the returned gradient and every parameter gradient equal central differences (within 1e-6) of the masked composition (the masks held fixed at those the sublayers drew)."""
    common.setup('numpy', 'manual', 'float64', seed = 6)
    layer = make_block(kind, causal, dropout = PROB)
    x, r = common.gaussian((2, 3, D), 62), common.gaussian((2, 3, D), 63)
    for p in layer.parameters():
        p.grad = None
    layer.forward(common.as_input(x), True)
    masks = common.masks_of(layer)
    dx    = common.to_np(layer.backward(common.as_input(r)))
    pg    = common.grad_arrays(layer)
    assert len(pg) == len(common.param_arrays(layer)) and all(g is not None for g in pg.values())
    common.fd_check_composition(layer, x, r, dx, pg, masks, 2, causal, norm_of(kind), 'gelu')


@pytest.mark.parametrize('kind, causal', [('block', False), ('rms', True)], ids = ['layer-full', 'rms-causal'])
def test_ac07_with_training_false_dropout_has_no_effect(kind, causal):
    """AC-07 / section 5: block.forward(x, training = False) with dropout = 0.5 equals the same block with dropout = 0.0 and the same weights (within 1e-12), and equals the reference composition without masks; the Dropout sublayers keep no mask."""
    common.setup('numpy', 'manual', 'float64')
    with_drop = make_block(kind, causal, dropout = 0.5)
    without   = make_block(kind, causal, dropout = 0.0)
    assert common.param_arrays(with_drop).keys() == common.param_arrays(without).keys()
    x = common.gaussian((2, 4, D), 64)
    common.assert_close(common.forward_np(with_drop, x, False), common.forward_np(without, x, False), 1e-12, 'dropout 0.5 vs 0.0')
    common.assert_close(common.forward_np(with_drop, x, False), reference(with_drop, x, kind, causal), 1e-10, 'reference')
    assert all(getattr(s, 'mask', None) is None for s in with_drop.sublayers() if 'dropout' in s.name)


def test_ac07_with_training_false_the_gradients_are_those_of_the_block_without_dropout():
    """AC-07 / section 8: after a training = False forward pass the backward gradients (input and parameters) of a dropout = 0.5 block equal those of the same block with dropout = 0.0 within 1e-12."""
    common.setup('numpy', 'manual', 'float64')
    with_drop, without = make_block('block', False, dropout = 0.5), make_block('block', False, dropout = 0.0)
    x, r = common.gaussian((2, 3, D), 65), common.gaussian((2, 3, D), 66)
    outs = []
    for layer in (with_drop, without):
        for p in layer.parameters():
            p.grad = None
        layer.forward(common.as_input(x), False)
        outs.append((common.to_np(layer.backward(common.as_input(r))), common.grad_arrays(layer)))
    common.assert_close(outs[0][0], outs[1][0], 1e-12, 'dx')
    for k in outs[1][1]:
        common.assert_close(outs[0][1][k], outs[1][1][k], 1e-12, k)


def test_ac07_without_dropout_there_are_no_dropout_sublayers_and_training_has_no_effect():
    """AC-07 / section 8: dropout = 0.0 has no dropout_1 / dropout_2 sublayer, and the training flag does not change forward or backward values (bit for bit)."""
    common.setup('numpy', 'manual', 'float64')
    layer = make_block('block', False)
    assert not [s for s in layer.sublayers() if 'dropout' in s.name]
    x, r = common.gaussian((2, 3, D), 67), common.gaussian((2, 3, D), 68)
    results = []
    for training in (True, False):
        for p in layer.parameters():
            p.grad = None
        out = common.to_np(layer.forward(common.as_input(x), training))
        dx  = common.to_np(layer.backward(common.as_input(r)))
        results.append((out, dx, common.grad_arrays(layer)))
    assert np.array_equal(results[0][0], results[1][0]) and np.array_equal(results[0][1], results[1][1])
    assert all(np.array_equal(results[0][2][k], results[1][2][k]) for k in results[0][2])


def test_ac07_a_seeded_backend_gives_the_same_masks_again():
    """AC-07 / section 8: after B.seed(s) the masks and the training forward value are the same as after a second B.seed(s); another seed gives other masks."""
    from ztlearn import backend as B
    common.setup('numpy', 'manual', 'float64')
    layer = make_block('block', False, dropout = PROB)
    x = common.gaussian((2, 4, D), 69)
    runs = []
    for seed in (9, 9, 10):
        B.seed(seed)
        runs.append(drawn(layer, x))
    assert np.array_equal(runs[0][0], runs[1][0])
    assert all(np.array_equal(a, b) for a, b in zip(runs[0][1], runs[1][1]))
    assert not np.array_equal(runs[0][1][0], runs[2][1][0])


def test_ac07_dropout_leaves_the_parameter_count_and_names_unchanged():
    """AC-07: the block with dropout has the same parameter names as without (the Dropout layers have no parameters)."""
    common.setup('numpy', 'manual', 'float64')
    assert sorted(common.param_arrays(make_block('block', False, dropout = PROB))) == sorted(common.param_arrays(make_block('block', False)))


def test_ac07_a_frozen_block_with_dropout_returns_the_gradient_and_sets_no_parameter_gradient():
    """AC-07 / section 8: a frozen block with dropout, training = True: the input gradient is returned (finite, not 0) and no descendant parameter has a gradient."""
    common.setup('numpy', 'manual', 'float64', seed = 7)
    layer = make_block('block', False, dropout = PROB)
    layer.trainable = False
    x, r = common.gaussian((2, 3, D), 71), common.gaussian((2, 3, D), 72)
    _, dx, pg = common.manual_pass(layer, x, r)
    assert np.all(np.isfinite(dx)) and np.any(dx != 0.0) and all(g is None for g in pg.values())


# ------------------------------------------------------------------ AC-10

@pytest.mark.parametrize('causal', [False, True], ids = ['full', 'causal'])
@pytest.mark.parametrize('length', [1, 3, 9])
def test_ac10_a_block_built_for_6_positions_gives_reference_values_and_gradients_on_other_lengths(length, causal):
    """AC-10: a block built with (6, D) gives the reference composition values (within 1e-10), attention weights of shape (N, h, T, T) and gradients that agree with central differences (within 1e-6) for sequences of length 1, 3 and 9, causal and not."""
    common.setup('numpy', 'manual', 'float64')
    layer = make_block('block', causal, built_len = 6)
    x, r = common.gaussian((2, length, D), 81 + length), common.gaussian((2, length, D), 91 + length)
    _, dx, pg = common.manual_pass(layer, x, r)
    common.assert_close(common.forward_np(layer, x, False), reference(layer, x, 'block', causal), 1e-10, 'output')
    assert common.to_np(layer.attention_weights).shape == (2, 2, length, length)
    assert dx.shape == x.shape
    common.fd_check(layer, x, r, dx, pg)


def test_ac10_the_same_block_runs_on_several_lengths_in_a_row():
    """AC-10: forward and backward of one block on lengths 9, 1, 6, 3 in a row each give the shapes of the pass at hand."""
    common.setup('numpy', 'manual', 'float64')
    layer = make_block('block', True)
    for length in (9, 1, 6, 3):
        out, dx, _ = common.manual_pass(layer, common.gaussian((2, length, D), length), common.gaussian((2, length, D), 5))
        assert out.shape == dx.shape == (2, length, D)
        assert common.to_np(layer.attention_weights).shape == (2, 2, length, length)
