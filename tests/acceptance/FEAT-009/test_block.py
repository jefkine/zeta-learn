# -*- coding: utf-8 -*-
"""FEAT-009 AC-07: TransformerBlock with a feed_forward layer. The sublayer feed_forward is the given instance, the parameter names, the forward
pass against the block formula (computed by the test from the block's own norm and attention sublayers and a numpy reference of the given
layer), gradients against finite differences and between modes and backends, dropout and RMS normalisation, a layer with only a forward pass."""

import numpy as np
import pytest

import f9common as common
from ztlearn.dl.layers import Layer

D, E, T, N = 4, 3, 5, 2


class ForwardOnly(Layer):
    """ a test-local layer with only create_parameters, forward and (inherited) output_shape: y = x * scale + x, scale of shape (D,), initially ones """

    def create_parameters(self):
        from ztlearn import backend as B
        self.add_parameter('scale', B.ones((self.input_shape[-1],)))

    def forward(self, inputs, training = False):
        return inputs * self.scale.value + inputs


def make_block(top_k = 2, num = E, heads = 2, normalization = 'layer', dropout = 0.0, causal = False, built_len = T, seed = 7, units = 5, name = 'lyr',
               feed_forward = 'moe'):
    from ztlearn.dl.layers import TransformerBlock
    if isinstance(feed_forward, str):
        feed_forward = common.moe_class()(num, top_k = top_k, units = units)
    block = TransformerBlock(heads, dropout = dropout, causal = causal, normalization = normalization, feed_forward = feed_forward)
    block.name = name
    block.build((built_len, D))
    common.seed_layer(block, seed)
    return block


def parts(block):
    return {s.name.split('/')[-1]: s for s in block.sublayers()}


def internal(block, x):
    """ (a, norm_2(a)) of the block for the input x, from the block's own norm and attention sublayers (inference) as numpy """
    s  = parts(block)
    xb = common.as_input(x)
    a  = xb + s['attention'].forward(s['norm_1'].forward(xb, False), False)
    return common.to_np(a).astype(np.float64), common.to_np(s['norm_2'].forward(a, False)).astype(np.float64)


def ff_params(block):
    ff = parts(block)['feed_forward']
    return {common.short(ff, p): common.to_np(p.value).astype(np.float64) for p in ff.parameters()}


def formula(block, x, num = E, top_k = 2, activation = 'gelu'):
    """ y = a + moe(norm_2(a)), a = x + attention(norm_1(x)): norm and attention from the block's sublayers, the mixture by the numpy reference """
    a, h = internal(block, x)
    return a + common.moe_ref(h, ff_params(block), num, top_k, activation)[0]


def tie_free(block, x, ks):
    """ the gate of the block's mixture drawn so that no kept set of the positions is a near tie (the scores are those of norm_2(a)) """
    return common.tie_free_gate(parts(block)['feed_forward'], internal(block, x)[1], ks)


# ------------------------------------------------------------------ structure

def test_ac07_the_sublayer_named_feed_forward_is_the_given_instance_and_the_others_are_unchanged():
    """AC-07 / FR-06: the sublayers of the block are norm_1, attention, norm_2, feed_forward in this order, named lyr/<short>; the sublayer feed_forward is the very instance that was given; its own sublayers are named lyr/feed_forward/gate and lyr/feed_forward/expert_<i>; with dropout > 0 dropout_1 and dropout_2 follow."""
    common.setup('numpy', 'manual', 'float64')
    given = common.moe_class()(E, top_k = 2)
    block = make_block(feed_forward = given)
    subs  = block.sublayers()
    assert [s.name for s in subs] == ['lyr/norm_1', 'lyr/attention', 'lyr/norm_2', 'lyr/feed_forward']
    assert subs[3] is given and given.name == 'lyr/feed_forward'
    assert [s.name for s in given.sublayers()] == ['lyr/feed_forward/gate'] + ['lyr/feed_forward/expert_{}'.format(i) for i in range(E)]
    assert tuple(given.input_shape) == (T, D) and tuple(given.output_shape) == (T, D)
    assert [type(s).__name__ for s in subs[:3]] == ['LayerNormalization', 'MultiHeadAttention', 'LayerNormalization']
    with_dropout = make_block(dropout = 0.2)
    assert [s.name.split('/')[-1] for s in with_dropout.sublayers()] == ['norm_1', 'attention', 'norm_2', 'feed_forward', 'dropout_1', 'dropout_2']


@pytest.mark.parametrize('normalization', ['layer', 'rms'])
def test_ac07_parameter_names_are_those_of_section_5(normalization):
    """AC-07 / section 5: the parameters of the block with MixtureOfExperts(E, top_k = 2) are the parameters of the default block (norm_1, attention, norm_2) in the same order, followed by lyr/feed_forward/gate/weights, gate/bias and for every expert lyr/feed_forward/expert_<i>/hidden/weights, hidden/bias, output/weights, output/bias."""
    from ztlearn.dl.layers import TransformerBlock
    common.setup('numpy', 'manual', 'float64')
    default = TransformerBlock(2, normalization = normalization)
    default.name = 'lyr'
    default.build((T, D))
    before = [p.name for p in default.parameters() if '/feed_forward/' not in p.name]
    block  = make_block(normalization = normalization)
    names  = [p.name for p in block.parameters()]
    want   = ['lyr/feed_forward/gate/weights', 'lyr/feed_forward/gate/bias']
    for i in range(E):
        want += ['lyr/feed_forward/expert_{}/{}'.format(i, s) for s in ('hidden/weights', 'hidden/bias', 'output/weights', 'output/bias')]
    assert names == before + want
    assert before[0] == 'lyr/norm_1/gamma' and 'lyr/attention/query/weights' in before and 'lyr/norm_2/gamma' in before


def test_ac07_attention_weights_keeps_working_with_the_given_layer():
    """AC-07 / section 4: block.attention_weights is None before the first pass and an untraced (N, h, T, T) array after it, with the given feed_forward."""
    common.setup('numpy', 'manual', 'float64')
    block = make_block(causal = True)
    assert block.attention_weights is None
    common.forward_np(block, common.gaussian((N, T, D), 3))
    assert tuple(block.attention_weights.shape) == (N, 2, T, T) and common.is_plain(block.attention_weights)


# ------------------------------------------------------------------ forward

@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('top_k', [None, 2])
@pytest.mark.parametrize('normalization, causal', [('layer', False), ('layer', True), ('rms', False)], ids = ['layer', 'layer-causal', 'rms'])
def test_ac07_forward_equals_the_block_formula(normalization, causal, top_k, backend_name, dtype):
    """AC-07 / FR-06: forward (inference) equals y = a + moe(norm_2(a)), a = x + attention(norm_1(x)), computed by the test from the block's norm and attention sublayers and the numpy reference of the mixture, within 1e-10 (float64) and 1e-4 (float32), for layer and RMS normalisation, causal or not, top_k None and 2, on both backends."""
    common.setup(backend_name, 'manual', dtype)
    block = make_block(top_k, normalization = normalization, causal = causal)
    x = np.asarray(common.gaussian((N, T, D), 11), dtype = np.dtype(dtype)).astype(np.float64)
    tie_free(block, x, [2])
    out = common.forward_np(block, x, False)
    assert out.shape == x.shape and out.dtype.name == dtype
    common.assert_close(out, formula(block, x, E, top_k), 1e-10 if dtype == 'float64' else 1e-4, 'forward')
    common.assert_close(common.forward_np(block, x, True), out, 1e-12, 'training flag without dropout')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac07_a_block_built_for_one_length_runs_on_others(backend_name):
    """AC-07 / section 8: a block built for (6, D) with the given layer equals the formula on sequence lengths 1, 3 and 6 (float64, 1e-10)."""
    common.setup(backend_name, 'manual', 'float64')
    block = make_block(built_len = 6)
    for length in (1, 3, 6):
        x = common.gaussian((N, length, D), 20 + length)
        if length > 1:
            tie_free(block, x, [2])
        common.assert_close(common.forward_np(block, x, False), formula(block, x), 1e-10, 'length {}'.format(length))


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac07_another_shape_preserving_layer_can_be_given(backend_name):
    """AC-07 / FR-06: Dense(D) given as feed_forward: the sublayer is that Dense, the parameters are lyr/feed_forward/weights and bias, the output is a + (norm_2(a) W + b) within 1e-10 (float64), and the hand-written backward agrees with finite differences (numpy)."""
    from ztlearn.dl.layers import Dense
    common.setup(backend_name, 'manual', 'float64')
    given = Dense(D)
    block = make_block(feed_forward = given)
    assert parts(block)['feed_forward'] is given
    assert [p.name for p in block.parameters()][-2:] == ['lyr/feed_forward/weights', 'lyr/feed_forward/bias']
    x = common.gaussian((N, T, D), 12)
    a, h = internal(block, x)
    w, b = (common.to_np(p.value) for p in given.parameters())
    common.assert_close(common.forward_np(block, x, False), a + common.affine(h, w, b), 1e-10, 'forward')
    if backend_name == 'numpy':
        r = common.gaussian((N, T, D), 13)
        _, dx, pg = common.manual_pass(block, x, r)
        common.fd_check(block, x, r, dx, pg)


# ------------------------------------------------------------------ gradients

@pytest.mark.parametrize('top_k', [None, 2])
@pytest.mark.parametrize('normalization, causal', [('layer', False), ('layer', True), ('rms', True)], ids = ['layer', 'layer-causal', 'rms-causal'])
def test_ac07_manual_gradients_equal_central_differences(normalization, causal, top_k):
    """AC-07 / FR-06: on numpy (float64) the hand-written backward of the block with the mixture (layer and RMS normalisation, causal or not, top_k None and 2, at a point where the kept sets of the gate have a gap of at least 0.05) agrees with central differences for the input and every parameter (relative error below 1e-5)."""
    common.setup('numpy', 'manual', 'float64')
    block = make_block(top_k, normalization = normalization, causal = causal, num = 3)
    x, r = common.gaussian((N, 3, D), 14), common.gaussian((N, 3, D), 15)
    tie_free(block, x, [2])
    _, dx, pg = common.manual_pass(block, x, r)
    assert len(pg) == len(block.parameters()) and all(g is not None for g in pg.values())
    common.fd_check(block, x, r, dx, pg)


@pytest.mark.parametrize('top_k', [None, 2])
@pytest.mark.parametrize('normalization', ['layer', 'rms'])
def test_ac07_the_tape_equals_the_manual_gradients_on_numpy(normalization, top_k):
    """AC-07: on numpy (float64) the tape's output, input gradient and parameter gradients of the block with the mixture equal the hand-written backward's within 1e-8."""
    common.setup('numpy', 'manual', 'float64')
    block = make_block(top_k, normalization = normalization, causal = True)
    x, r = common.gaussian((N, T, D), 16), common.gaussian((N, T, D), 17)
    tie_free(block, x, [2])
    out_m, dx_m, pg_m = common.manual_pass(block, x, r)
    common.setup('numpy', 'auto', 'float64')
    out_a, dx_a, pg_a = common.auto_pass(block, x, r, 'numpy')
    common.assert_close(out_a, out_m, 1e-8, 'forward')
    common.assert_close(dx_a, dx_m, 1e-8, 'dx')
    assert sorted(pg_a) == sorted(pg_m)
    for n in pg_m:
        assert pg_a[n] is not None, n
        common.assert_close(pg_a[n], pg_m[n], 1e-8, n)


@pytest.mark.parametrize('mode', ['manual', 'auto'])
@pytest.mark.parametrize('top_k', [None, 2])
@pytest.mark.parametrize('normalization', ['layer', 'rms'])
def test_ac07_torch_equals_numpy(normalization, top_k, mode):
    """AC-07: on torch, in manual and in auto mode, the output, input gradient and parameter gradients of the block with the mixture equal numpy's (manual) from the same weights within 1e-8 (float64)."""
    common.need('torch')
    common.setup('numpy', 'manual', 'float64')
    block = make_block(top_k, normalization = normalization, causal = True)
    x, r = common.gaussian((N, T, D), 16), common.gaussian((N, T, D), 17)
    tie_free(block, x, [2])
    out_n, dx_n, pg_n = common.manual_pass(block, x, r)
    values = {n: common.to_np(p.value) for n, p in common.by_name(block).items()}
    common.setup('torch', mode, 'float64')
    other = make_block(top_k, normalization = normalization, causal = True)
    for n, p in common.by_name(other).items():
        common.set_param(p, values[n])
    out, dx, pg = common.pass_for(mode, other, x, r, 'torch')
    common.assert_close(out, out_n, 1e-8, 'forward')
    common.assert_close(dx, dx_n, 1e-8, 'dx')
    assert sorted(pg) == sorted(pg_n)
    for n in pg_n:
        assert pg[n] is not None, n
        common.assert_close(pg[n], pg_n[n], 1e-8, n)


# ------------------------------------------------------------------ dropout

@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac07_with_dropout_inference_is_the_formula_and_training_drops(backend_name):
    """AC-07 / section 8: with dropout = 0.3 the inference forward equals the formula (1e-10) and a training forward after B.seed differs from it; the sublayers dropout_1 and dropout_2 exist after feed_forward."""
    from ztlearn import backend as B
    common.setup(backend_name, 'manual', 'float64')
    block = make_block(dropout = 0.3)
    x = common.gaussian((N, T, D), 18)
    tie_free(block, x, [2])
    inference = common.forward_np(block, x, False)
    common.assert_close(inference, formula(block, x), 1e-10, 'inference')
    B.seed(5)
    assert np.any(common.forward_np(block, x, True) != inference)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac07_with_dropout_a_seeded_backend_gives_the_same_gradients_in_both_modes(backend_name):
    """AC-07 / section 8: for a block with dropout = 0.3 and the mixture, after B.seed(5) the forward value, the input gradient and the parameter gradients of the auto mode equal those of the manual mode on the same backend (same masks) within 1e-8."""
    from ztlearn import backend as B
    common.need(backend_name)
    x, r = common.gaussian((N, T, D), 19), common.gaussian((N, T, D), 20)
    results = {}
    for md in ('manual', 'auto'):
        common.setup(backend_name, md, 'float64')
        block = make_block(dropout = 0.3)
        tie_free(block, x, [2])
        B.seed(5)
        results[md] = common.pass_for(md, block, x, r, backend_name)
    (out_m, dx_m, pg_m), (out_a, dx_a, pg_a) = results['manual'], results['auto']
    common.assert_close(out_a, out_m, 1e-8, 'forward')
    common.assert_close(dx_a, dx_m, 1e-8, 'dx')
    assert sorted(pg_a) == sorted(pg_m)
    for n in pg_m:
        common.assert_close(pg_a[n], pg_m[n], 1e-8, n)


# ------------------------------------------------------------------ a layer with only a forward pass

@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac07_a_layer_with_only_forward_is_used_and_its_parameter_is_named(backend_name):
    """AC-07: a test-local Layer with only create_parameters and forward, given as feed_forward, is the sublayer feed_forward, its parameter is lyr/feed_forward/scale, and the forward output is a + 2 * norm_2(a) within 1e-10 (float64)."""
    common.setup(backend_name, 'manual', 'float64')
    given = ForwardOnly()
    block = make_block(feed_forward = given)
    assert parts(block)['feed_forward'] is given
    assert [p.name for p in block.parameters()][-1] == 'lyr/feed_forward/scale'
    x = common.gaussian((N, T, D), 21)
    a, h = internal(block, x)
    scale = common.to_np(given.scale.value).astype(np.float64)       # seeded by make_block, not the initial ones
    common.assert_close(common.forward_np(block, x, False), a + h * (scale + 1.0), 1e-10, 'forward')


def small_model(backend_name, mode):
    from ztlearn.dl.layers import Dense, TransformerBlock
    from ztlearn.dl.models import Sequential
    common.setup(backend_name, mode, 'float64')
    model = Sequential(init_method = 'he_uniform')
    model.add(Dense(D, input_shape = (3, 5)))
    model.add(TransformerBlock(2, feed_forward = ForwardOnly()))
    model.add(Dense(3))
    model.compile(loss = 'mse', optimizer = common.optimizer(0.05))
    common.seed_model(model, 3)
    return model


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac07_a_layer_with_only_forward_trains_in_auto_mode(backend_name):
    """AC-07 / section 8: in auto mode on either backend a training batch of Dense, TransformerBlock(feed_forward = a layer with only forward), Dense gives a finite loss and changes every parameter, the one of the given layer included."""
    model  = small_model(backend_name, 'auto')
    before = common.param_values(model)
    assert any(n.endswith('/feed_forward/scale') for n in before)
    loss, _ = model.train_on_batch(common.gaussian((6, 3, 5), 51), common.gaussian((6, 3, 3), 52), epoch_num = 1, batch_num = 0, batch_size = 6)
    assert np.isfinite(loss)
    after = common.param_values(model)
    assert sorted(before) == sorted(after)
    assert all(not np.array_equal(before[n], after[n]) for n in before), [n for n in before if np.array_equal(before[n], after[n])]


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac07_a_layer_with_only_forward_raises_not_implemented_error_in_manual_mode(backend_name):
    """AC-07 / section 8: in manual mode the same training batch raises NotImplementedError (the base class behaviour of backward), on either backend."""
    model = small_model(backend_name, 'manual')
    with pytest.raises(NotImplementedError):
        model.train_on_batch(common.gaussian((6, 3, 5), 51), common.gaussian((6, 3, 3), 52), epoch_num = 1, batch_num = 0, batch_size = 6)
