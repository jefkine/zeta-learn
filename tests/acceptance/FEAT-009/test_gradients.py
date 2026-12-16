# -*- coding: utf-8 -*-
"""FEAT-009 AC-04 (manual gradients against central differences at points without a tie in the kept set) and AC-05 (modes and backends
agree: manual and auto, numpy and torch, torch against numpy), plus the no-hand-written-backward check of FR-04 and the exact zero gradient of
an expert that is not kept anywhere."""

import numpy as np
import pytest

import f9common as common

D, E = 4, 4
KS      = [None, 1, 2]
KS_IDS  = ['None', '1', '2']
SHAPES    = [(D,), (3, D)]
SHAPE_IDS = ['rank2', 'rank3']
BATCH     = {(D,): 5, (3, D): 2}


def prepared(shape, top_k, seed = 7, units = 5, num = E):
    """ (layer, x, r): random expert weights, gate weights drawn so that the gap between the k-th and the (k + 1)-th score is at least MIN_GAP
    at every position (a finite-difference step of 1e-6 cannot change the kept set), and the kept set varies over the positions """
    layer = common.build_moe(num, top_k, units, 'gelu', shape, seed)
    x     = common.gaussian((BATCH[shape],) + shape, 30 + seed)
    r     = common.gaussian((BATCH[shape],) + shape, 60 + seed)
    scores = common.tie_free_gate(layer, x, [top_k if top_k is not None else 1])
    assert common.score_gap(scores, top_k) >= common.MIN_GAP
    return layer, x, r


# ------------------------------------------------------------------ AC-04

@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('shape', SHAPES, ids = SHAPE_IDS)
@pytest.mark.parametrize('top_k', KS, ids = KS_IDS)
def test_ac04_manual_gradients_equal_central_differences(top_k, shape, backend_name):
    """AC-04 / FR-04: in float64 the input gradient and the gradient of every parameter (gate and experts) of the hand-written backward of sum(forward(x) * R) agree with central differences (relative error below 1e-5), for top_k in {None, 1, 2}, inputs of rank 2 and 3, at points where the gap between the k-th and the (k + 1)-th gate score is at least 0.05 at every position."""
    common.setup(backend_name, 'manual', 'float64')
    layer, x, r = prepared(shape, top_k)
    out, dx, pg = common.manual_pass(layer, x, r)
    assert len(pg) == len(layer.parameters()) and all(g is not None for g in pg.values())
    common.fd_check(layer, x, r, dx, pg)


@pytest.mark.parametrize('activation', ['relu', 'tanh'])
def test_ac04_other_activations(activation):
    """AC-04: the same finite-difference agreement with the activations relu and tanh inside the experts (top_k = 2, numpy, float64; the relu inputs are away from the kink for the seeded values)."""
    common.setup('numpy', 'manual', 'float64')
    layer = common.build_moe(E, 2, 5, activation, (3, D), 9)
    x, r  = common.gaussian((2, 3, D), 39), common.gaussian((2, 3, D), 69)
    common.tie_free_gate(layer, x, [2])
    out, dx, pg = common.manual_pass(layer, x, r)
    common.fd_check(layer, x, r, dx, pg)


def test_ac04_backward_follows_the_formula_of_section_4():
    """AC-04 / section 4: the input gradient and the gate gradients equal the formulas of the spec written out in numpy (g_i = w[i] g, g_w[i] = sum over the last axis of g * y_i, g_s = w * (g_w - sum_i w[i] g_w[i]), dx = gate.backward(g_s) + sum_i expert_i.backward(g_i)): g_s is checked through the gate bias gradient, which is the sum of g_s over the positions, and the gate weight gradient x^T g_s, within 1e-10 (numpy, float64, top_k = 2)."""
    common.setup('numpy', 'manual', 'float64')
    layer, x, r = prepared((3, D), 2, seed = 5)
    _, dx, pg = common.manual_pass(layer, x, r)
    p = common.param_arrays(layer)
    y, w, outs = common.moe_ref(x, p, E, 2)
    g_w = np.stack([np.sum(r * outs[i], axis = -1) for i in range(E)], axis = -1)
    g_s = w * (g_w - np.sum(w * g_w, axis = -1, keepdims = True))
    rows_x, rows_s = x.reshape(-1, D), g_s.reshape(-1, E)
    common.assert_close(pg['gate/bias'], rows_s.sum(axis = 0).reshape(1, E), 1e-10, 'gate bias gradient')
    common.assert_close(pg['gate/weights'], rows_x.T @ rows_s, 1e-10, 'gate weight gradient')
    # an expert's output-bias gradient is the sum of g_i = w[i] g over the positions
    for i in range(E):
        common.assert_close(pg['expert_{}/output/bias'.format(i)], (w[..., i:i + 1] * r).reshape(-1, D).sum(axis = 0).reshape(1, D), 1e-10, 'expert {} output bias'.format(i))
    # dx: the experts' and the gate's share, from finite differences of the reference with the kept set held fixed
    def f(v):
        return float(np.sum(common.moe_ref(v, p, E, 2)[0] * r))
    common.assert_close(dx, common.fd_grad(f, x), 1e-7, 'dx', 1e-5)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('mode', ['manual', 'auto'])
@pytest.mark.parametrize('top_k', [1, 2])
def test_ac04_an_expert_that_is_kept_nowhere_gets_exactly_zero_gradients(top_k, mode, backend_name):
    """AC-04 / FR-02 / FR-04: when an expert is kept at no position (its gate bias is far below the others) its weight is exactly 0, so every parameter of that expert has an exactly zero gradient, in manual and in auto mode; the kept experts' gradients are not all zero."""
    common.setup(backend_name, mode, 'float64')
    layer = common.build_moe(E, top_k, 5, 'gelu', (3, D), 3)
    parts = common.by_name(layer)
    common.set_param(parts['gate/weights'], 0.1 * common.gaussian((D, E), 4))
    common.set_param(parts['gate/bias'], np.array([[1.0, 0.8, 0.6, -50.0]]))
    x, r = common.gaussian((2, 3, D), 5), common.gaussian((2, 3, D), 6)
    out, dx, pg = common.pass_for(mode, layer, x, r, backend_name)
    zero = lambda g: g is None or bool(np.all(g == 0))      # a gradient that was never produced counts as zero
    assert all(zero(g) for n, g in pg.items() if n.startswith('expert_3/')), [n for n, g in pg.items() if n.startswith('expert_3/') and not zero(g)]
    assert any(not zero(g) for n, g in pg.items() if n.startswith('expert_0/'))
    common.assert_close(out, common.moe_ref(x, common.param_arrays(layer), E, top_k)[0], 1e-10, 'forward')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_ac04_with_one_expert_the_gate_gradients_are_zero(mode, backend_name):
    """AC-04 / section 5: with num_experts = 1 the gate weights are the constant 1, so the gradients of the gate weights and bias are 0 (within 1e-12), the expert's gradients are not, in manual and auto mode on both backends."""
    common.setup(backend_name, mode, 'float64')
    layer = common.build_moe(1, None, 5, 'gelu', (3, D), 3)
    x, r = common.gaussian((2, 3, D), 5), common.gaussian((2, 3, D), 6)
    _, dx, pg = common.pass_for(mode, layer, x, r, backend_name)
    for n in ('gate/weights', 'gate/bias'):
        assert pg[n] is None or np.max(np.abs(pg[n])) <= 1e-12, n        # a gradient that was never produced counts as zero
    assert np.any(pg['expert_0/hidden/weights'] != 0) and np.any(dx != 0)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_ac04_top_k_equal_to_num_experts_gives_the_gradients_of_top_k_none(mode, backend_name):
    """AC-04 / section 5: top_k = num_experts gives the same output, input gradient and parameter gradients as top_k = None from the same weights (within 1e-12), in manual and auto mode."""
    common.setup(backend_name, mode, 'float64')
    x, r = common.gaussian((2, 3, D), 5), common.gaussian((2, 3, D), 6)
    results = []
    for k in (None, E):
        layer = common.build_moe(E, k, 5, 'gelu', (3, D), 3)
        results.append(common.pass_for(mode, layer, x, r, backend_name))
    (o1, d1, g1), (o2, d2, g2) = results
    common.assert_close(o2, o1, 1e-12, 'output')
    common.assert_close(d2, d1, 1e-12, 'dx')
    assert sorted(g1) == sorted(g2)
    for n in g1:
        common.assert_close(g2[n], g1[n], 1e-12, n)


def test_ac04_a_second_backward_sets_the_gradients_it_does_not_add_to_them():
    """AC-04 / layer contract: two forward + backward passes on the same data leave the same parameter gradients as one (backward sets parameter.grad, it does not accumulate)."""
    common.setup('numpy', 'manual', 'float64')
    layer, x, r = prepared((3, D), 2)
    _, _, first = common.manual_pass(layer, x, r)
    first = {n: g.copy() for n, g in first.items()}
    _, _, second = common.manual_pass(layer, x, r)
    for n in first:
        common.assert_close(second[n], first[n], 1e-14, n)


# ------------------------------------------------------------------ AC-05

TOL = 1e-8


@pytest.mark.parametrize('shape', SHAPES, ids = SHAPE_IDS)
@pytest.mark.parametrize('top_k', KS, ids = KS_IDS)
def test_ac05_the_tape_gradients_equal_the_manual_gradients_on_numpy(top_k, shape):
    """AC-05 / FR-04: on numpy (float64) from the same weights the tape's output, input gradient and parameter gradients equal the hand-written backward's within 1e-8, for top_k in {None, 1, 2} and inputs of rank 2 and 3."""
    common.setup('numpy', 'manual', 'float64')
    layer, x, r = prepared(shape, top_k, seed = 11)
    out_m, dx_m, pg_m = common.manual_pass(layer, x, r)
    common.setup('numpy', 'auto', 'float64')
    out_a, dx_a, pg_a = common.auto_pass(layer, x, r, 'numpy')
    common.assert_close(out_a, out_m, TOL, 'forward')
    common.assert_close(dx_a, dx_m, TOL, 'dx')
    assert sorted(pg_a) == sorted(pg_m) and len(pg_m) == len(layer.parameters())
    for n in pg_m:
        assert pg_a[n] is not None and pg_m[n] is not None, n
        common.assert_close(pg_a[n], pg_m[n], TOL, n)


@pytest.mark.parametrize('mode', ['manual', 'auto'])
@pytest.mark.parametrize('shape', SHAPES, ids = SHAPE_IDS)
@pytest.mark.parametrize('top_k', KS, ids = KS_IDS)
def test_ac05_torch_equals_numpy_in_both_modes(top_k, shape, mode):
    """AC-05: on torch, in manual and in auto mode, the output, input gradient and parameter gradients equal numpy's (manual) from the same weights within 1e-8 (float64), for top_k in {None, 1, 2} and inputs of rank 2 and 3."""
    common.need('torch')
    common.setup('numpy', 'manual', 'float64')
    layer, x, r = prepared(shape, top_k, seed = 11)
    out_n, dx_n, pg_n = common.manual_pass(layer, x, r)
    values = {n: common.to_np(p.value) for n, p in common.by_name(layer).items()}
    common.setup('torch', mode, 'float64')
    other = common.build_moe(E, top_k, 5, 'gelu', shape, 11)
    for n, p in common.by_name(other).items():
        common.set_param(p, values[n])
    out, dx, pg = common.pass_for(mode, other, x, r, 'torch')
    common.assert_close(out, out_n, TOL, 'forward')
    common.assert_close(dx, dx_n, TOL, 'dx')
    assert sorted(pg) == sorted(pg_n)
    for n in pg_n:
        assert pg[n] is not None, n
        common.assert_close(pg[n], pg_n[n], TOL, n)


@pytest.mark.parametrize('dtype', ['float32'])
@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_ac05_torch_equals_numpy_in_float32(mode, dtype):
    """AC-05 / section 3: in float32 the torch output and gradients (manual and auto) equal numpy's (manual) within 1e-4 (top_k = 2, rank 3)."""
    common.need('torch')
    common.setup('numpy', 'manual', dtype)
    layer, x, r = prepared((3, D), 2, seed = 12)
    out_n, dx_n, pg_n = common.manual_pass(layer, x, r)
    values = {n: common.to_np(p.value) for n, p in common.by_name(layer).items()}
    common.setup('torch', mode, dtype)
    other = common.build_moe(E, 2, 5, 'gelu', (3, D), 12)
    for n, p in common.by_name(other).items():
        common.set_param(p, values[n])
    out, dx, pg = common.pass_for(mode, other, x, r, 'torch')
    common.assert_close(out, out_n, 1e-4, 'forward')
    common.assert_close(dx, dx_n, 1e-4, 'dx')
    for n in pg_n:
        common.assert_close(pg[n], pg_n[n], 1e-4, n)


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac05_engine_gradients_agree_in_every_configuration(backend_name, mode):
    """AC-05: through the differentiation engines (a one-layer model, loss = mean over the batch of sum(y * R), top_k = 2) the parameter gradients and the loss of each of the four configurations equal those of the numpy manual engine within 1e-8 (float64)."""
    def grads(bn, md):
        common.setup(bn, md, 'float64')
        layer = common.moe_class()(E, top_k = 2, units = 5)
        model = common.one_layer_model(layer, (3, D))
        common.seed_layer(layer, 11)
        x, r = common.gaussian((2, 3, D), 41), common.gaussian((2, 3, D), 71)
        common.tie_free_gate(layer, x, [2])
        return common.engine_grads(model, x, r, objective = common.DotObjective())

    want = grads('numpy', 'manual')
    got  = grads(backend_name, mode)
    assert abs(float(got[0]) - float(want[0])) <= TOL
    assert sorted(got[1]) == sorted(want[1]) and len(want[1]) == 2 + 4 * E
    for n in want[1]:
        common.assert_close(got[1][n], want[1][n], TOL, n)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac05_auto_mode_never_calls_a_hand_written_backward(monkeypatch, backend_name):
    """AC-05 / FR-04: in auto mode on either backend a training batch of Dense, MixtureOfExperts (top_k = 2), Dense runs with the backward of every layer class (the sublayers included), every activation and every objective replaced by a function that raises, and changes every parameter that has a gradient."""
    from ztlearn.dl.layers import Dense
    from ztlearn.dl.models import Sequential
    common.setup(backend_name, 'auto', 'float64')
    model = Sequential(init_method = 'he_uniform')
    model.add(Dense(D, input_shape = (3, 5)))
    model.add(common.moe_class()(E, top_k = 2, units = 6))
    model.add(Dense(3))
    model.compile(loss = 'mse', optimizer = common.optimizer(0.05))
    common.seed_model(model, 3)
    common.forbid_manual_backward(monkeypatch, model)
    before = common.param_values(model)
    loss, _ = model.train_on_batch(common.gaussian((6, 3, 5), 51), common.gaussian((6, 3, 3), 52), epoch_num = 1, batch_num = 0, batch_size = 6)
    assert np.isfinite(loss)
    after = common.param_values(model)
    assert sorted(before) == sorted(after)
    moved = [n for n in before if not np.array_equal(before[n], after[n])]
    assert any('/gate/' in n for n in moved) and any('/expert_0/' in n for n in moved), moved


def test_ac05_the_replacement_is_effective_in_manual_mode(monkeypatch):
    """AC-05 (control): with the same replacement manual mode fails for a model with the layer, so the test above is not vacuous."""
    from ztlearn.dl.layers import Dense
    from ztlearn.dl.models import Sequential
    common.setup('numpy', 'manual', 'float64')
    model = Sequential(init_method = 'he_uniform')
    model.add(Dense(D, input_shape = (3, 5)))
    model.add(common.moe_class()(E, top_k = 2, units = 6))
    model.compile(loss = 'mse', optimizer = common.optimizer(0.05))
    common.forbid_manual_backward(monkeypatch, model)
    with pytest.raises(AssertionError):
        model.train_on_batch(common.gaussian((6, 3, 5), 51), common.gaussian((6, 3, D), 52), epoch_num = 1, batch_num = 0, batch_size = 6)


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac05_three_training_steps_agree_with_numpy_manual(backend_name, mode):
    """AC-05: three adam steps of Dense, MixtureOfExperts (top_k = 2), Dense from the same seeded weights give the same parameters in every configuration as numpy manual within 1e-6 (float64)."""
    from ztlearn.dl.layers import Dense
    from ztlearn.dl.models import Sequential

    def trained(bn, md):
        common.setup(bn, md, 'float64')
        model = Sequential(init_method = 'he_uniform')
        model.add(Dense(D, input_shape = (3, 5)))
        model.add(common.moe_class()(E, top_k = 2, units = 6))
        model.add(Dense(3))
        model.compile(loss = 'mse', optimizer = common.optimizer(0.05))
        common.seed_model(model, 3)
        x, y = common.gaussian((6, 3, 5), 51), common.gaussian((6, 3, 3), 52)
        for i in range(3):
            model.train_on_batch(x, y, epoch_num = i + 1, batch_num = i, batch_size = 6)
        return common.param_values(model)

    want, got = trained('numpy', 'manual'), trained(backend_name, mode)
    assert sorted(want) == sorted(got)
    for n in want:
        common.assert_close(got[n], want[n], 1e-6, n)
