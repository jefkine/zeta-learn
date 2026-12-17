# -*- coding: utf-8 -*-
"""FEAT-010 AC-05: manual and auto mode agree (1e-8), torch agrees with numpy (1e-8, float64), and gradients of chosen parameters agree with
central finite differences (relative error below 1e-5).

Finite differences are only taken at a point without a tie in a kept set: the weights are built so that the gap between the k-th and the
(k+1)-th gate score is at least GAP_MIN at every position of every block (checked here, from the output of each block's public `gate`
sublayer; the test fails loudly with the gap otherwise), and a step of FD_STEP cannot change a kept set. The same test also runs with
expert_top_k = None, where no kept set exists. The agreement tests use expert_top_k = 2 and None."""

import itertools

import numpy as np
import pytest

import f10common as common

MODEL_SEED, MODEL_SCALE = 7, 0.8     # the seeded weights (gap checked below: about 0.02 for layer norm and 0.1 for rms)
VARIANTS = [('layer', 'learned'), ('rms', 'sinusoidal')]
TOPS     = [None, 2]


def build(backend_name, mode, top_k, normalization, positional, **extra):
    common.setup(backend_name, mode, 'float64')
    model = common.gpt_class()(num_experts = common.EXPERTS_EQ, expert_top_k = top_k, normalization = normalization, positional = positional,
                               **dict(common.EQ, **extra))
    model.compile(optimizer = common.optimizer())
    common.seed_random(model, MODEL_SEED, MODEL_SCALE)
    return model


def batch():
    return common.tokens_np(4, 5, 7, seed = 4), common.tokens_np(4, 5, 7, seed = 5)


def grads_of(backend_name, mode, top_k, normalization, positional):
    model = build(backend_name, mode, top_k, normalization, positional)
    x, y = batch()
    return common.int_grads(model, x, y)


@pytest.mark.parametrize('normalization, positional', VARIANTS)
@pytest.mark.parametrize('top_k', TOPS, ids = ['topNone', 'top2'])
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac05_manual_and_auto_gradients_agree(backend_name, top_k, normalization, positional):
    """AC-05: for a GPT with experts (4 experts, expert_top_k None and 2; both normalizations and positional layers) the parameter gradients in
    manual and auto mode agree within 1e-8 on numpy and on torch (float64), and so do the losses; the gradient names are the parameter names."""
    manual = grads_of(backend_name, 'manual', top_k, normalization, positional)
    auto   = grads_of(backend_name, 'auto', top_k, normalization, positional)
    assert abs(manual[0] - auto[0]) <= 1e-8
    assert sorted(manual[1]) == sorted(auto[1])
    assert any('/feed_forward/gate/weights' in n for n in manual[1]) and any('/expert_3/output/bias' in n for n in manual[1])
    for name in manual[1]:
        common.assert_close(auto[1][name], manual[1][name], 1e-8, name)
    assert any(np.any(g != 0) for g in manual[1].values())


@pytest.mark.parametrize('normalization, positional', VARIANTS)
@pytest.mark.parametrize('top_k', TOPS, ids = ['topNone', 'top2'])
@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_ac05_torch_gradients_agree_with_numpy(mode, top_k, normalization, positional):
    """AC-05: for a GPT with experts the gradients and the loss on torch (manual and auto) equal those on numpy (manual) within 1e-8 (float64),
    for expert_top_k None and 2."""
    common.need('torch')
    want = grads_of('numpy', 'manual', top_k, normalization, positional)
    got  = grads_of('torch', mode, top_k, normalization, positional)
    assert abs(got[0] - want[0]) <= 1e-8
    assert sorted(got[1]) == sorted(want[1])
    for name in want[1]:
        common.assert_close(got[1][name], want[1][name], 1e-8, name)


@pytest.mark.parametrize('normalization, positional', VARIANTS)
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac05_the_logits_agree_across_backends_for_top_k_two(backend_name, mode, normalization, positional):
    """AC-05: for expert_top_k = 2 the logits (float64) of every configuration equal those of numpy / manual within 1e-8 (the same experts are
    kept on both backends)."""
    ref = build('numpy', 'manual', 2, normalization, positional)
    x, _ = batch()
    want = common.to_np(ref.forward(x))
    model = build(backend_name, mode, 2, normalization, positional)
    common.assert_close(model.forward(x), want, 1e-8, 'logits')


def test_ac05_the_checker_of_the_gap_sees_a_tie():
    """Guard: min_gate_gap is the smallest distance between the k-th and (k+1)-th gate score over blocks and positions: with the gate set to
    equal scores it is 0, so a tie would be reported."""
    model = build('numpy', 'manual', 2, 'layer', 'learned')
    x, _ = batch()
    assert common.min_gate_gap(model, x, 2) > 0
    for p in model.parameters():
        if '/feed_forward/gate/' in p.name:
            p.value[...] = 0.0
    assert common.min_gate_gap(model, x, 2) == 0.0


FD_PARAMETERS = ['embedding_1/weights', 'transformerblock_1/attention/query/weights', 'transformerblock_1/feed_forward/gate/weights',
                 'transformerblock_1/feed_forward/expert_0/hidden/weights', 'transformerblock_2/feed_forward/gate/bias',
                 'transformerblock_2/feed_forward/expert_3/output/weights', 'transformerblock_2/norm_2/gamma', 'dense_1/weights']


@pytest.mark.parametrize('normalization, positional', VARIANTS)
@pytest.mark.parametrize('top_k', TOPS, ids = ['topNone', 'top2'])
@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac05_chosen_gradients_agree_with_central_finite_differences(backend_name, mode, top_k, normalization, positional):
    """AC-05: for 8 chosen parameters (embedding, an attention weight, the gate weights of block 1, the gate bias of block 2, one expert's hidden
    and output weights, a norm gain, the final Dense weights) the entry with the largest gradient agrees with the central difference of the
    loss (step 1e-6, float64) to a relative error below 1e-5, in every configuration, for expert_top_k None and 2. With expert_top_k = 2 the point
    is checked first: the gap between the 2nd and 3rd largest gate score is at least GAP_MIN at every position of every block."""
    model = build(backend_name, mode, top_k, normalization, positional)
    x, y  = batch()
    if top_k is not None:
        gap = common.min_gate_gap(model, x, top_k)
        assert gap >= common.GAP_MIN, 'the finite-difference point has a near tie in a kept set: gap {:.3g} < {}'.format(gap, common.GAP_MIN)
    loss, grads = common.int_grads(model, x, y)
    values = {p.name: p for p in model.parameters()}
    for name in FD_PARAMETERS:
        param = values[name]
        g     = grads[name]
        idx   = np.unravel_index(int(np.argmax(np.abs(g))), g.shape)
        assert abs(g[idx]) > 1e-6, (name, g[idx])
        base = common.to_np(param.value)

        def loss_at(delta):
            moved = base.copy()
            moved[idx] += delta
            from ztlearn import backend as B
            param.value[...] = B.asarray(moved, dtype = B.dtype(param.value))
            return common.int_grads(model, x, y)[0]

        fd = (loss_at(common.FD_STEP) - loss_at(-common.FD_STEP)) / (2 * common.FD_STEP)
        loss_at(0.0)
        rel = abs(fd - g[idx]) / max(abs(fd), abs(g[idx]))
        assert rel < 1e-5, '{}{}: finite difference {:.8g}, gradient {:.8g}, relative error {:.3g}'.format(name, tuple(int(i) for i in idx), fd, g[idx], rel)


def test_ac05_every_kept_expert_has_a_gradient_and_the_gate_gets_one():
    """AC-05 (control): with expert_top_k = 2 of 4 experts the gradient of the gate weights is non-zero in every block, and each expert of the
    model has a non-zero gradient somewhere (every expert is kept at some position of the batch)."""
    model = build('numpy', 'manual', 2, 'layer', 'learned')
    x, y = batch()
    _, grads = common.int_grads(model, x, y)
    for b in (1, 2):
        assert np.any(grads['transformerblock_{}/feed_forward/gate/weights'.format(b)] != 0)
    for b, e in itertools.product((1, 2), range(4)):
        assert np.any(grads['transformerblock_{}/feed_forward/expert_{}/hidden/weights'.format(b, e)] != 0), (b, e)
