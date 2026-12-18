# -*- coding: utf-8 -*-
"""FEAT-014 AC-04: DecoderBlock forward. The output equals the three lines of section 4 composed here from the block's own sublayers, and a
numpy formula of the whole block from its weights (f14common.block_ref), within 1e-10 for each normalization, with dropout 0 and, in
inference, with dropout above 0 (the identity); in training with dropout the output equals the formula with the masks the Dropout
sublayers drew; with causal = True changing x after position t leaves the outputs up to t unchanged; changing any context position
changes every output position."""

import numpy as np
import pytest

import f14common as common


def sublayers(block):
    return {s.name.split('/')[-1]: s for s in block.sublayers()}


def composed(block, x, c, training = False):
    """ the three lines of section 4 with the block's own sublayers, dropout sublayers included when there are any """
    sub = sublayers(block)

    def drop(name, h):
        return sub[name].forward(h, training) if name in sub else h

    xs, cs = common.arr(x), common.arr(c)
    a = xs + drop('dropout_1', sub['attention'].forward(sub['norm_1'].forward(xs, training), training))
    b = a + drop('dropout_2', sub['cross_attention'].forward([sub['norm_2'].forward(a, training), cs], training))
    return b + drop('dropout_3', sub['feed_forward'].forward(sub['norm_3'].forward(b, training), training))


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('case_id', common.BLOCK_IDS)
def test_ac04_output_equals_the_composition_of_the_sublayers_and_the_numpy_formula(backend_name, case_id):
    """AC-04: forward([x, context]) equals (1) the three lines a = x + attention(norm_1(x)), b = a + cross_attention([norm_2(a), context]),
    y = b + feed_forward(norm_3(b)) composed from the block's own sublayers and (2) the numpy formula of the whole block computed from its
    weights, within 1e-10 (float64), for each normalization, causal, units, activation, with other lengths than at build."""
    common.setup(backend_name, 'manual', 'float64')
    case  = common.BLOCK_CASES[case_id]
    block = common.make_decoder(case)
    x, c  = common.inputs_for(case)
    out   = block.forward(common.pair(x, c), False)
    assert tuple(out.shape) == (case['n'], case['t'], case['d'])
    common.assert_close(out, common.to_np(composed(block, x, c)), 1e-10, 'composition of the sublayers')
    want, wa, wc = common.block_ref(x, c, common.param_arrays(block), case['heads'], case['causal'], case['norm'], case['act'])
    common.assert_close(out, want, 1e-10, 'numpy formula')
    common.assert_close(block.attention_weights, wa, 1e-10, 'attention_weights')
    common.assert_close(block.cross_attention_weights, wc, 1e-10, 'cross_attention_weights')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('case_id', ['layer_causal', 'rms_causal'])
def test_ac04_float32_within_1e_4_and_the_result_is_float32(backend_name, case_id):
    """AC-04 / FR-05: in float32 the output is float32 and equals the numpy formula within 1e-4."""
    common.setup(backend_name, 'manual', 'float32')
    case  = common.BLOCK_CASES[case_id]
    block = common.make_decoder(case)
    x, c  = common.inputs_for(case)
    xs, cs = common.arr(x), common.arr(c)
    out   = block.forward([xs, cs], False)
    assert common.dtype_name(out) == 'float32'
    want, _, _ = common.block_ref(common.to_np(xs), common.to_np(cs), common.param_arrays(block), case['heads'], case['causal'], case['norm'], case['act'])
    common.assert_close(out, want, 1e-4, 'output')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('norm', ['layer', 'rms'])
def test_ac04_dropout_is_the_identity_in_inference(backend_name, norm):
    """AC-04: with dropout 0.4 and training False the output equals that of the same block with dropout 0 and the same weights (all
    parameters set by name), and equals the numpy formula without masks, within 1e-10, on both backends."""
    common.setup(backend_name, 'manual', 'float64')
    case  = dict(common.BLOCK_CASES['layer_causal'], norm = norm)
    plain = common.make_decoder(case, name = 'dec', dropout = 0.0)
    drop  = common.make_decoder(case, name = 'dec', dropout = 0.4)
    assert [p.name for p in plain.parameters()] == [p.name for p in drop.parameters()]
    for a, b in zip(plain.parameters(), drop.parameters()):
        np.testing.assert_array_equal(common.to_np(a.value), common.to_np(b.value))
    x, c = common.inputs_for(case)
    got  = common.to_np(drop.forward(common.pair(x, c), False))
    common.assert_close(got, common.to_np(plain.forward(common.pair(x, c), False)), 1e-10, 'dropout block vs dropout 0 block')
    want, _, _ = common.block_ref(x, c, common.param_arrays(drop), case['heads'], case['causal'], norm, case['act'])
    common.assert_close(got, want, 1e-10, 'numpy formula')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac04_in_training_the_output_equals_the_formula_with_the_masks_of_the_dropout_sublayers(backend_name):
    """AC-04 / section 4: with dropout 0.3 and training True the output equals the formula in which drop_i(h) = h * mask_i, the masks being
    those the three Dropout sublayers drew (their mask attribute); the masks differ from each other and contain zeros (dropout acts)."""
    common.setup(backend_name, 'manual', 'float64', seed = 5)
    case  = dict(common.BLOCK_CASES['layer_causal'], t = 6, n = 3)
    block = common.make_decoder(case, dropout = 0.3)
    x, c  = common.inputs_for(case)
    out   = common.to_np(block.forward(common.pair(x, c), True))
    sub   = sublayers(block)
    masks = [common.to_np(sub['dropout_{}'.format(i)].mask) for i in (1, 2, 3)]
    assert all(np.any(m == 0) for m in masks), 'a mask of rate 0.3 over 72 entries has zeros'
    assert not np.array_equal(masks[0], masks[1]) and not np.array_equal(masks[1], masks[2])
    want, _, _ = common.block_ref(x, c, common.param_arrays(block), case['heads'], case['causal'], case['norm'], case['act'], masks)
    common.assert_close(out, want, 1e-10, 'masked formula')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('norm', ['layer', 'rms'])
def test_ac04_causal_block_outputs_do_not_depend_on_later_positions_of_x(backend_name, norm):
    """AC-04 / section 4: with causal = True (the default) changing x at positions after t leaves the outputs at positions 0..t unchanged
    (within 1e-12) for every t, and the output at position t + 1 does change."""
    common.setup(backend_name, 'manual', 'float64')
    case  = dict(common.BLOCK_CASES['layer_causal'], t = 6, norm = norm)
    block = common.make_decoder(case)
    x, c  = common.inputs_for(case)
    base  = common.forward_np(block, x, c)
    for t in range(case['t'] - 1):
        x2 = x.copy()
        x2[:, t + 1:, :] += 0.7 * common.formula_input(x2[:, t + 1:, :].shape, 0.3 * t)
        out = common.forward_np(block, x2, c)
        assert np.max(np.abs(out[:, :t + 1] - base[:, :t + 1])) <= 1e-12, t
        assert np.max(np.abs(out[:, t + 1] - base[:, t + 1])) > 1e-6, t


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac04_the_default_is_causal_and_causal_false_sees_later_positions(backend_name):
    """AC-04: DecoderBlock(num_heads) without the causal argument is causal; with causal = False a change of x at the last position changes
    the output at position 0."""
    from ztlearn.dl.layers import DecoderBlock
    common.setup(backend_name, 'manual', 'float64')
    case = dict(common.BLOCK_CASES['layer_causal'], t = 4)
    x, c = common.inputs_for(case)
    results = {}
    for label, kwargs in (('default', {}), ('false', {'causal': False})):
        block = DecoderBlock(case['heads'], **kwargs)
        block.name = 'dec'
        block.build([(case['t'], case['d']), (case['s'], case['c'])])
        common.seed_random(block, 3)
        base = common.forward_np(block, x, c)
        x2   = x.copy()
        x2[:, -1, :] += 0.9 * common.formula_input(x2[:, -1, :].shape, 0.7)   # not a constant: a layer norm would remove a constant shift
        results[label] = np.max(np.abs(common.forward_np(block, x2, c)[:, 0] - base[:, 0]))
    assert results['default'] <= 1e-12 and results['false'] > 1e-6, results


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('case_id', ['layer_causal', 'rms_causal', 'layer_noncausal', 'rms_h1_t1_s1'])
def test_ac04_every_output_position_depends_on_every_context_position(backend_name, case_id):
    """AC-04 / section 4: changing any single context position changes every output position (also with causal = True: every position sees
    the whole context), by more than 1e-8."""
    common.setup(backend_name, 'manual', 'float64')
    case  = common.BLOCK_CASES[case_id]
    block = common.make_decoder(case)
    x, c  = common.inputs_for(case)
    base  = common.forward_np(block, x, c)
    for s in range(case['s']):
        c2 = c.copy()
        c2[:, s, :] += 0.8
        out = common.forward_np(block, x, c2)
        assert np.all(np.max(np.abs(out - base), axis = (0, 2)) > 1e-8), (case_id, s)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac04_the_context_is_used_as_given_not_normalised(backend_name):
    """AC-04 / section 4: the block does not normalise the context: scaling the context by 3 gives the output of the formula with the
    scaled context (the keys and values are computed from the context as given), and that differs from the output for the unscaled one."""
    common.setup(backend_name, 'manual', 'float64')
    case  = common.BLOCK_CASES['layer_causal']
    block = common.make_decoder(case)
    x, c  = common.inputs_for(case)
    p     = common.param_arrays(block)
    out3  = common.forward_np(block, x, 3.0 * c + 0.5)
    want, _, _ = common.block_ref(x, 3.0 * c + 0.5, p, case['heads'], case['causal'], case['norm'], case['act'])
    common.assert_close(out3, want, 1e-10, 'scaled context')
    assert np.max(np.abs(out3 - common.forward_np(block, x, c))) > 1e-6


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac04_the_same_context_array_can_be_given_to_two_blocks(backend_name):
    """AC-04 / section 4: two blocks may be given the very same context array; each output equals its own formula and the context array is
    not changed by either forward pass."""
    common.setup(backend_name, 'manual', 'float64')
    case = common.BLOCK_CASES['layer_causal']
    one, two = common.make_decoder(case, name = 'a', seed = 3), common.make_decoder(case, name = 'b', seed = 4)
    x, c = common.inputs_for(case)
    cs   = common.arr(c)
    before = common.to_np(cs)
    for block in (one, two):
        out = block.forward([common.arr(x), cs], False)
        want, _, _ = common.block_ref(x, c, common.param_arrays(block), case['heads'], case['causal'], case['norm'], case['act'])
        common.assert_close(out, want, 1e-10, block.name)
    np.testing.assert_array_equal(common.to_np(cs), before)
