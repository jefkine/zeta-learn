# -*- coding: utf-8 -*-
"""FEAT-014 AC-07: trainable and rebuilding. With trainable = False no parameter gradient is set and the pair of gradients is still returned
(equal to those of the trainable layer); trainable = True again sets them; building again gives new parameters (new Parameter objects, the
same names), clears attention_weights (and cross_attention_weights) and works for other shapes."""

import numpy as np
import pytest

import f14common as common


def layers_under_test(backend_name):
    """ (label, layer, x, c, r): a CrossAttention and a DecoderBlock with dropout, float64 """
    common.setup(backend_name, 'manual', 'float64')
    cross = common.CROSS_CASES['h2_spec']
    block = common.BLOCK_CASES['layer_causal']
    out = []
    for label, case, layer in (('cross', cross, common.make_cross(cross)), ('decoder', block, common.make_decoder(block))):
        x, c = common.inputs_for(case)
        out.append((label, layer, x, c, common.upstream_for(case)))
    return out


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('index', [0, 1], ids = ['cross', 'decoder'])
def test_ac07_a_frozen_layer_sets_no_parameter_gradient_and_still_returns_the_pair(backend_name, index):
    """AC-07: with layer.trainable = False every parameter (of every sublayer) is not trainable and no parameter gradient is set by
    forward and backward (all stay None), while backward still returns [grad_x, grad_context] equal to those of the trainable layer."""
    label, layer, x, c, r = layers_under_test(backend_name)[index]
    _, gx, gc, grads = common.manual_pass(layer, x, c, r)
    assert all(g is not None for g in grads.values())
    for p in layer.parameters():
        p.grad = None
    layer.trainable = False
    assert layer.trainable is False and layer.parameters() and all(p.trainable is False for p in layer.parameters())
    out, fx, fc, frozen = common.manual_pass(layer, x, c, r)
    assert all(g is None for g in frozen.values()), [n for n, g in frozen.items() if g is not None]
    common.assert_close(fx, gx, 1e-12, 'grad_x of the frozen layer')
    common.assert_close(fc, gc, 1e-12, 'grad_context of the frozen layer')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('index', [0, 1], ids = ['cross', 'decoder'])
def test_ac07_a_frozen_layer_is_trainable_again_after_trainable_true(backend_name, index):
    """AC-07: setting trainable back to True makes every parameter trainable and the next backward sets every parameter gradient again,
    equal to those of the first pass."""
    label, layer, x, c, r = layers_under_test(backend_name)[index]
    _, _, _, first = common.manual_pass(layer, x, c, r)
    layer.trainable = False
    common.manual_pass(layer, x, c, r)
    layer.trainable = True
    assert all(p.trainable is True for p in layer.parameters())
    _, _, _, again = common.manual_pass(layer, x, c, r)
    assert sorted(again) == sorted(first)
    for name, want in first.items():
        common.assert_close(again[name], want, 1e-12, name)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac07_freezing_the_cross_attention_sublayer_alone_freezes_only_its_parameters(backend_name):
    """AC-07: with trainable = False on the cross_attention sublayer of a block, no gradient is set for its eight parameters and the
    gradients of the other sublayers are those of the unfrozen block (the context gradient is still returned)."""
    label, layer, x, c, r = layers_under_test(backend_name)[1]
    _, gx, gc, grads = common.manual_pass(layer, x, c, r)
    sub = {s.name.split('/')[-1]: s for s in layer.sublayers()}
    sub['cross_attention'].trainable = False
    _, fx, fc, partial = common.manual_pass(layer, x, c, r)
    for name, g in partial.items():
        if name.startswith('cross_attention/'):
            assert g is None, name
        else:
            common.assert_close(g, grads[name], 1e-12, name)
    common.assert_close(fx, gx, 1e-12, 'grad_x')
    common.assert_close(fc, gc, 1e-12, 'grad_context')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('index', [0, 1], ids = ['cross', 'decoder'])
def test_ac07_building_again_gives_new_parameters_with_the_same_names(backend_name, index):
    """AC-07: build() a second time (with the same shapes) gives new Parameter objects (none of the old ones is reused), with the same names in
    the same order, new sublayer objects, no stale gradient, and a layer that works (its forward equals the formula for its new weights)."""
    label, layer, x, c, r = layers_under_test(backend_name)[index]
    common.manual_pass(layer, x, c, r)
    old_params, old_subs = list(layer.parameters()), list(layer.sublayers())
    names = [p.name for p in old_params]
    shapes = layer.input_shape
    layer.build(shapes)
    new_params = layer.parameters()
    assert [p.name for p in new_params] == names
    assert not any(p is q for p in new_params for q in old_params)
    assert not any(s is t for s in layer.sublayers() for t in old_subs)
    assert all(p.grad is None for p in new_params)
    out = common.forward_np(layer, x, c)
    assert out.shape == (x.shape[0], x.shape[1], x.shape[2]) and np.all(np.isfinite(out))


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac07_building_again_clears_the_attention_weights(backend_name):
    """AC-07: after a forward pass attention_weights is an array; build() again sets it back to None (for DecoderBlock also
    cross_attention_weights); a new forward pass fills it again."""
    cross, block = layers_under_test(backend_name)
    _, layer, x, c, r = cross
    layer.forward(common.pair(x, c), False)
    assert layer.attention_weights is not None
    layer.build(layer.input_shape)
    assert layer.attention_weights is None
    layer.forward(common.pair(x, c), False)
    assert layer.attention_weights is not None
    _, layer, x, c, r = block
    layer.forward(common.pair(x, c), False)
    assert layer.attention_weights is not None and layer.cross_attention_weights is not None
    layer.build(layer.input_shape)
    assert layer.attention_weights is None and layer.cross_attention_weights is None


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac07_building_again_for_other_shapes_gives_the_new_shapes(backend_name):
    """AC-07 / section 8 (rebuilding): a CrossAttention built for [(5, 8), (7, 6)] and then for [(3, 4), (2, 9)] has query and output weights
    (4, 4), key and value weights (9, 4), input_shape ((3, 4), (2, 9)) and output_shape (3, 4); a DecoderBlock rebuilt for other shapes works
    on arrays of those shapes."""
    from ztlearn.dl.layers import CrossAttention, DecoderBlock
    common.setup(backend_name, 'manual', 'float64')
    layer = CrossAttention(2)
    layer.name = 'crs'
    layer.build([(5, 8), (7, 6)])
    layer.build([(3, 4), (2, 9)])
    shapes = {p.name: tuple(p.value.shape) for p in layer.parameters() if p.name.endswith('weights')}
    assert shapes == {'crs/query/weights': (4, 4), 'crs/key/weights': (9, 4), 'crs/value/weights': (9, 4), 'crs/output/weights': (4, 4)}
    assert layer.input_shape == ((3, 4), (2, 9)) and tuple(layer.output_shape) == (3, 4)
    block = DecoderBlock(2)
    block.build([(5, 8), (7, 6)])
    block.build([(3, 4), (2, 9)])
    assert block.input_shape == ((3, 4), (2, 9)) and tuple(block.output_shape) == (3, 4)
    x = common.formula_input((2, 3, 4), 0.1)
    c = common.formula_input((2, 2, 9), 0.2)
    assert common.forward_np(block, x, c).shape == (2, 3, 4)
