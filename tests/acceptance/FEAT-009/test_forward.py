# -*- coding: utf-8 -*-
"""FEAT-009 AC-02: forward pass against a plain numpy reference computed by the test from the layer's own weights (gate scores, kept set with the
lower index first on a tie, softmax over the kept experts, expert outputs, weighted sum), and the rows of spec section 5."""

import numpy as np
import pytest

import f9common as common

D, E = 4, 4
TOL  = {'float64': 1e-10, 'float32': 1e-4}
SHAPES    = [(D,), (3, D), (2, 3, D)]
SHAPE_IDS = ['rank2', 'rank3', 'rank4']
KS        = [None, 1, 2, E]
KS_IDS    = ['None', '1', '2', 'E']


def prepared(shape, top_k, dtype, units = None, activation = 'gelu', seed = 7, batch = 3):
    """ (layer, x as the layer receives it (rounded to dtype), float64 parameters): random weights, gate scores with a gap of at least MIN_GAP at the kept boundary """
    layer = common.build_moe(E, top_k, units, activation, shape, seed)
    x     = common.gaussian((batch,) + shape, 20 + seed)
    x     = np.asarray(x, dtype = np.dtype(dtype)).astype(np.float64)
    common.tie_free_gate(layer, x, [1, 2, E] if top_k is None else [top_k])
    return layer, x, common.param_arrays(layer)


@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('top_k', KS, ids = KS_IDS)
@pytest.mark.parametrize('shape', SHAPES, ids = SHAPE_IDS)
def test_ac02_forward_equals_the_numpy_reference(shape, top_k, backend_name, dtype):
    """AC-02 / FR-01 / FR-02: for random weights the output equals the reference the test computes from the layer's weights (gate scores, kept set, softmax over the kept experts, weighted sum of the expert outputs) within 1e-10 (float64) and 1e-4 (float32), for top_k in {None, 1, 2, num_experts}, inputs of rank 2, 3 and 4, on numpy and torch."""
    common.setup(backend_name, 'manual', dtype)
    layer, x, p = prepared(shape, top_k, dtype)
    out = common.forward_np(layer, x, False)
    ref, w, _ = common.moe_ref(x, p, E, top_k)
    assert out.dtype.name == dtype and out.shape == x.shape
    common.assert_close(out, ref, TOL[dtype], 'forward')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('activation', common.ACTIVATIONS)
def test_ac02_every_activation_is_used_in_every_expert(backend_name, activation):
    """AC-02 / FR-01: with activation 'gelu', 'relu' or 'tanh' (computed by the test with Python's math module) the output equals the reference (float64, top_k = 2, 1e-10); the activation reaches all experts."""
    common.setup(backend_name, 'manual', 'float64')
    layer, x, p = prepared((3, D), 2, 'float64', activation = activation, seed = 9)
    ref, _, _ = common.moe_ref(x, p, E, 2, activation)
    common.assert_close(common.forward_np(layer, x), ref, 1e-10, 'forward ' + activation)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_units_one_and_an_explicit_hidden_size(backend_name):
    """AC-02 / section 8: units = 1 and units = 9 give the reference output (float64, 1e-10), and the hidden weights have that many columns."""
    common.setup(backend_name, 'manual', 'float64')
    for units in (1, 9):
        layer, x, p = prepared((3, D), 2, 'float64', units = units, seed = 4)
        assert p['expert_0/hidden/weights'].shape == (D, units) and p['expert_3/output/weights'].shape == (units, D)
        ref, _, _ = common.moe_ref(x, p, E, 2)
        common.assert_close(common.forward_np(layer, x), ref, 1e-10, 'units {}'.format(units))


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_the_training_flag_has_no_effect(backend_name):
    """AC-02 / section 4: the layer behaves the same in training and inference: forward(x, True) equals forward(x, False) bit for bit."""
    common.setup(backend_name, 'manual', 'float64')
    layer, x, _ = prepared((3, D), 2, 'float64')
    assert np.array_equal(common.forward_np(layer, x, True), common.forward_np(layer, x, False))


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('top_k', [None, 1, 2])
def test_ac02_a_batch_of_one_and_a_sequence_of_one_position(backend_name, top_k):
    """AC-02 / section 8: a batch of 1 (N = 1) on a rank 3 input, and a sequence of length 1 (shape (N, 1, D)) built for (1, D), equal the reference within 1e-10 (float64)."""
    common.setup(backend_name, 'manual', 'float64')
    for shape, batch in (((3, D), 1), ((1, D), 3)):
        layer, x, p = prepared(shape, top_k, 'float64', batch = batch)
        ref, _, _ = common.moe_ref(x, p, E, top_k)
        common.assert_close(common.forward_np(layer, x), ref, 1e-10, 'shape {} batch {}'.format(shape, batch))


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_a_different_sequence_length_on_a_later_pass(backend_name):
    """AC-02 / section 8: a layer built for (6, D) gives the reference output for sequence lengths 6, 2, 9 in a row (float64, 1e-10), gate_weights follows the last pass, and backward after the last pass returns the input gradient of its shape."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.build_moe(E, 2, None, 'gelu', (6, D), 3)
    p = common.param_arrays(layer)
    for length in (6, 2, 9):
        x = common.gaussian((2, length, D), 40 + length)
        common.tie_free_gate(layer, x, [2])
        p = common.param_arrays(layer)
        ref, w, _ = common.moe_ref(x, p, E, 2)
        common.assert_close(common.forward_np(layer, x), ref, 1e-10, 'length {}'.format(length))
        common.assert_close(layer.gate_weights, w, 1e-10, 'gate_weights length {}'.format(length))
    dx = common.to_np(layer.backward(common.as_input(common.gaussian((2, 9, D), 3))))
    assert dx.shape == (2, 9, D)


# ------------------------------------------------------------------ the rows of section 5

@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('shape', SHAPES, ids = SHAPE_IDS)
def test_ac02_zero_gate_weights_and_bias_give_the_mean_of_the_experts(backend_name, shape):
    """AC-02 / section 5: gate weights and bias set to 0 and top_k = None: every gate weight is 1 / E and the output is the mean of the E expert outputs (expert outputs by the reference), within 1e-10 (float64)."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.build_moe(E, None, None, 'gelu', shape, 5)
    parts = common.by_name(layer)
    common.set_param(parts['gate/weights'], np.zeros((D, E)))
    common.set_param(parts['gate/bias'], np.zeros((1, E)))
    x = common.gaussian((2,) + shape, 8)
    p = common.param_arrays(layer)
    outs = [common.ff_ref(x, p, 'expert_{}/'.format(i)) for i in range(E)]
    common.assert_close(common.forward_np(layer, x), sum(outs) / E, 1e-10, 'mean of the experts')
    common.assert_close(layer.gate_weights, np.full(x.shape[:-1] + (E,), 1.0 / E), 1e-12, 'gate_weights')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('bias', [0.0, 0.7])
def test_ac02_equal_gate_scores_with_top_k_2_keep_experts_0_and_1_with_weight_one_half(backend_name, bias):
    """AC-02 / section 5: equal gate scores (zero gate weights, equal biases 0 or 0.7) with top_k = 2 of 4 keep experts 0 and 1, each with the weight 0.5, the others 0; the output is the mean of experts 0 and 1."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.build_moe(E, 2, None, 'gelu', (3, D), 6)
    parts = common.by_name(layer)
    common.set_param(parts['gate/weights'], np.zeros((D, E)))
    common.set_param(parts['gate/bias'], np.full((1, E), bias))
    x = common.gaussian((2, 3, D), 12)
    p = common.param_arrays(layer)
    out = common.forward_np(layer, x)
    common.assert_close(layer.gate_weights, np.broadcast_to(np.array([0.5, 0.5, 0.0, 0.0]), (2, 3, E)), 1e-12, 'gate_weights')
    want = 0.5 * common.ff_ref(x, p, 'expert_0/') + 0.5 * common.ff_ref(x, p, 'expert_1/')
    common.assert_close(out, want, 1e-10, 'output')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('top_k', [None, 1])
@pytest.mark.parametrize('shape', SHAPES, ids = SHAPE_IDS)
def test_ac02_one_expert_equals_that_expert(backend_name, shape, top_k):
    """AC-02 / section 5: MixtureOfExperts(1) (and top_k = 1) on inputs of rank 2, 3 and 4 gives exactly the output of expert_0 (reference within 1e-10), with the gate weight 1."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.build_moe(1, top_k, None, 'gelu', shape, 11)
    x = common.gaussian((2,) + shape, 14)
    p = common.param_arrays(layer)
    common.assert_close(common.forward_np(layer, x), common.ff_ref(x, p, 'expert_0/'), 1e-10, 'single expert')
    common.assert_close(layer.gate_weights, np.ones(x.shape[:-1] + (1,)), 1e-12, 'gate_weights')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_top_k_equal_to_num_experts_equals_top_k_none(backend_name):
    """AC-02 / section 5: top_k = num_experts gives the same output as top_k = None from the same weights (within 1e-12)."""
    common.setup(backend_name, 'manual', 'float64')
    a = common.build_moe(E, None, None, 'gelu', (3, D), 2)
    b = common.build_moe(E, E,    None, 'gelu', (3, D), 2)
    x = common.gaussian((2, 3, D), 21)
    common.assert_close(common.forward_np(b, x), common.forward_np(a, x), 1e-12, 'top_k = E vs None')
    common.assert_close(b.gate_weights, a.gate_weights, 1e-12, 'gate_weights')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac02_the_reference_agrees_with_a_hand_computed_case(backend_name):
    """AC-02 (control of the reference): one expert is made the identity-like map y = x (hidden and output weights chosen so that gelu is not involved: relu on non-negative data), the gate gives the scores [ln 1, ln 3] in a fixed row; the output is (1 * e0 + 3 * e1) / 4 for top_k = None and e1 for top_k = 1, written down by hand."""
    common.setup(backend_name, 'manual', 'float64')
    out_none = {}
    for top_k in (None, 1):
        layer = common.build_moe(2, top_k, 1, 'relu', (1, 2), 1)
        parts = common.by_name(layer)
        # hidden = x[0] + x[1] (relu of a non-negative number), output = (h * a, h * b): expert 0 gives (h, 0), expert 1 gives (0, 2 h)
        common.set_param(parts['expert_0/hidden/weights'], np.array([[1.0], [1.0]]))
        common.set_param(parts['expert_0/hidden/bias'], np.zeros((1, 1)))
        common.set_param(parts['expert_0/output/weights'], np.array([[1.0, 0.0]]))
        common.set_param(parts['expert_0/output/bias'], np.zeros((1, 2)))
        common.set_param(parts['expert_1/hidden/weights'], np.array([[1.0], [1.0]]))
        common.set_param(parts['expert_1/hidden/bias'], np.zeros((1, 1)))
        common.set_param(parts['expert_1/output/weights'], np.array([[0.0, 2.0]]))
        common.set_param(parts['expert_1/output/bias'], np.zeros((1, 2)))
        common.set_param(parts['gate/weights'], np.zeros((2, 2)))
        common.set_param(parts['gate/bias'], np.array([[0.0, np.log(3.0)]]))
        x = np.array([[[1.0, 2.0]]])                       # h = 3 for both experts
        out_none[top_k] = common.forward_np(layer, x)
    common.assert_close(out_none[None], np.array([[[0.25 * 3.0, 0.75 * 6.0]]]), 1e-12, 'top_k None')
    common.assert_close(out_none[1], np.array([[[0.0, 6.0]]]), 1e-12, 'top_k 1')


# ------------------------------------------------------------------ AC-03: gate_weights

@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('shape', SHAPES, ids = SHAPE_IDS)
def test_ac03_gate_weights_is_none_before_the_first_pass_then_the_weights_of_the_last_pass(backend_name, shape):
    """AC-03 / FR-05: gate_weights is None on a new layer, still None after build and before the first forward pass; after a pass it has the shape (..., E) of the input without its last axis plus E and positive entries summing to 1 within 1e-6 per row (top_k = None)."""
    common.setup(backend_name, 'manual', 'float64')
    layer = common.moe_class()(E)
    assert layer.gate_weights is None
    layer = common.build_moe(E, None, None, 'gelu', shape, 3)
    assert layer.gate_weights is None
    x = common.gaussian((3,) + shape, 4)
    common.forward_np(layer, x)
    w = common.to_np(layer.gate_weights)
    assert w.shape == x.shape[:-1] + (E,)
    assert np.all(w > 0) and np.allclose(w.sum(axis = -1), 1.0, atol = 1e-6, rtol = 0)


@pytest.mark.parametrize('dtype', common.DTYPES)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('top_k', [1, 2, 3, E])
def test_ac03_exactly_k_non_zero_entries_on_the_k_largest_scores(top_k, backend_name, dtype):
    """AC-03 / FR-02: with top_k = k each row of gate_weights has exactly k non-zero entries, on the k largest gate scores (computed by the test), the others exactly 0, rows summing to 1 within 1e-6, values equal to the reference softmax over the kept experts (1e-10 float64, 1e-4 float32)."""
    common.setup(backend_name, 'manual', dtype)
    layer, x, p = prepared((3, D), top_k, dtype, seed = 13)
    common.forward_np(layer, x)
    w = common.to_np(layer.gate_weights)
    scores = common.affine(x, p['gate/weights'], p['gate/bias'])
    keep = common.kept_of(scores, top_k)
    assert np.array_equal(w != 0, keep)
    assert np.all((w != 0).sum(axis = -1) == top_k)
    assert np.all(w[~keep] == 0.0)
    assert np.allclose(w.sum(axis = -1), 1.0, atol = 1e-6, rtol = 0)
    common.assert_close(w, common.gate_ref(scores, top_k)[0], TOL[dtype], 'gate_weights')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('scores, top_k, kept', [
    ([1.0, 0.5, 0.5], 2, [0, 1]),
    ([0.5, 0.5, 0.1], 1, [0]),
    ([0.2, 0.9, 0.9, 0.9], 2, [1, 2]),
    ([0.3, 0.3, 0.3, 0.3], 3, [0, 1, 2]),
    ([0.1, 0.8, 0.8, 0.9], 3, [1, 2, 3])],
    ids = ['tie-for-second', 'tie-for-first', 'triple-tie', 'all-equal', 'tie-at-the-boundary'])
def test_ac03_ties_resolve_to_the_lower_index(scores, top_k, kept, backend_name):
    """AC-03 / FR-02: exact ties between gate scores (zero gate weights, the scores are the biases) keep the lower index first: the kept set is the one of the stable ordering, each kept expert gets the reference softmax weight over the kept ones, the others exactly 0."""
    common.setup(backend_name, 'manual', 'float64')
    num = len(scores)
    layer = common.build_moe(num, top_k, None, 'gelu', (2, D), 3)
    parts = common.by_name(layer)
    common.set_param(parts['gate/weights'], np.zeros((D, num)))
    common.set_param(parts['gate/bias'], np.array([scores]))
    x = common.gaussian((2, 2, D), 5)
    out = common.forward_np(layer, x)
    w = common.to_np(layer.gate_weights)
    assert [i for i in range(num) if w[0, 0, i] != 0] == kept
    want, _ = common.gate_ref(np.broadcast_to(np.array(scores), (2, 2, num)), top_k)
    common.assert_close(w, want, 1e-12, 'gate_weights')
    assert np.all(w[..., [i for i in range(num) if i not in kept]] == 0.0)
    p = common.param_arrays(layer)
    common.assert_close(out, common.moe_ref(x, p, num, top_k)[0], 1e-10, 'output')


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac03_gate_weights_is_not_traced(backend_name, mode):
    """AC-03 / FR-05: after a plain forward pass, after a pass the engine of the mode traces (the numpy tape, torch autograd) and after train_on_batch, gate_weights is an untraced array (not a Variable; a tensor without graph on torch) of finite values."""
    common.setup(backend_name, mode, 'float64')
    layer, x, _ = prepared((3, D), 2, 'float64')
    r = common.gaussian((3, 3, D), 77)
    common.forward_np(layer, x)
    assert common.is_plain(layer.gate_weights)
    if mode == 'auto':
        common.auto_pass(layer, x, r, backend_name)
        assert common.is_plain(layer.gate_weights)
    from ztlearn.dl.layers import Dense
    from ztlearn.dl.models import Sequential
    model = Sequential(init_method = 'he_uniform')
    model.add(Dense(D, input_shape = (3, 5)))
    moe = common.moe_class()(E, top_k = 2)
    model.add(moe)
    model.compile(loss = 'mse', optimizer = common.optimizer(0.01))
    assert moe.gate_weights is None
    model.train_on_batch(common.gaussian((6, 3, 5), 51), common.gaussian((6, 3, D), 52), epoch_num = 1, batch_num = 0, batch_size = 6)
    assert moe.gate_weights is not None and common.is_plain(moe.gate_weights)
    assert tuple(moe.gate_weights.shape) == (6, 3, E) and np.all(np.isfinite(common.to_np(moe.gate_weights)))


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('top_k', [None, 2])
def test_ac03_gate_weights_does_not_alias_what_backward_reads(backend_name, top_k):
    """AC-03 / FR-05: forward, backward (gradients A); forward again on the same data, overwrite the contents of gate_weights in place (zeros, then 0.123), backward: the input gradient and every parameter gradient equal A within 1e-12, and the next forward gives the same output."""
    common.setup(backend_name, 'manual', 'float64')
    layer, x, _ = prepared((3, D), top_k, 'float64', seed = 15)
    r = common.gaussian((3, 3, D), 78)
    out0, dx_a, pg_a = common.manual_pass(layer, x, r)
    for value in (0.0, 0.123):
        out = common.forward_np(layer, x)
        gw  = layer.gate_weights
        gw[...] = value
        assert np.all(common.to_np(gw) == value)
        dx = common.to_np(layer.backward(common.as_input(r)))
        pg = common.grad_arrays(layer)
        common.assert_close(dx, dx_a, 1e-12, 'dx after overwriting gate_weights with {}'.format(value))
        for n in pg_a:
            common.assert_close(pg[n], pg_a[n], 1e-12, n)
        common.assert_close(out, out0, 1e-12, 'forward')
        common.assert_close(common.forward_np(layer, x), out0, 1e-12, 'forward after the overwrite')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac03_gate_weights_is_not_in_the_saved_file_and_is_not_a_buffer(tmp_path, backend_name):
    """AC-03 / FR-05: after a forward pass the file written by save_weights has exactly the parameter names of the model (plus the format key) and no key naming gate_weights; the layer's buffers() is empty."""
    from ztlearn.dl.layers import Dense
    from ztlearn.dl.models import Sequential
    common.setup(backend_name, 'manual', 'float64')
    model = Sequential(init_method = 'he_uniform')
    model.add(Dense(D, input_shape = (3, 5)))
    moe = common.moe_class()(3, top_k = 2)
    model.add(moe)
    model.compile(loss = 'mse', optimizer = 'sgd')
    model.predict(common.gaussian((4, 3, 5), 3))
    assert moe.gate_weights is not None and moe.buffers() == {}
    path = model.save_weights(str(tmp_path / 'w'))
    with np.load(path, allow_pickle = False) as f:
        keys = list(f.files)
    assert sorted(k for k in keys if not k.startswith('__')) == sorted(p.name for p in model.parameters())
    assert not any('gate_weights' in k for k in keys)
