# -*- coding: utf-8 -*-
"""FEAT-010 AC-04: a GPT with experts equals, from the same weights, a Sequential assembled by this test from the public layers exactly as spec
section 4 writes them (Embedding, positional layer, optional Dropout, num_layers x TransformerBlock(..., feed_forward = MixtureOfExperts(...)),
final norm, Dense(vocab_size)). Weights are copied by position in parameters(); names and shapes are asserted to correspond (they are
identical, both are Sequentials with the same prefix). float64, tolerance 1e-10."""

import itertools

import numpy as np
import pytest

import f10common as common

ATOL   = 1e-10
SIZES  = dict(common.EQ)
EXPERTS = 3
CASES  = list(itertools.product([None, 2], common.NORMALIZATIONS, common.POSITIONALS, common.BACKENDS))
IDS    = ['top{}-{}-{}-{}'.format(*c) for c in CASES]


def pair(backend_name, top_k, normalization, positional, mode = 'manual', **extra):
    common.setup(backend_name, mode, 'float64')
    args  = dict(SIZES, normalization = normalization, positional = positional, **extra)
    model = common.gpt_class()(num_experts = EXPERTS, expert_top_k = top_k, **args)
    ref   = common.by_hand(num_experts = EXPERTS, expert_top_k = top_k, **args)
    for m in (model, ref):
        m.compile(loss = 'sparse_categorical_crossentropy', optimizer = common.optimizer())
    common.seed_random(model, 13, 0.6)
    common.copy_by_position(model, ref)
    return model, ref


@pytest.mark.parametrize('top_k, normalization, positional, backend_name', CASES, ids = IDS)
def test_ac04_logits_and_parameter_gradients_equal_those_of_the_hand_assembled_sequential(top_k, normalization, positional, backend_name):
    """AC-04: with the same weights, GPT(..., num_experts = 3, expert_top_k = k) and the hand-assembled Sequential give the same logits and the
    same parameter gradients (same loss, same batch) within 1e-10 in float64, for expert_top_k None and 2, both normalizations, both positional
    layers, on numpy and on torch (manual mode); the parameter names are identical and their shapes correspond."""
    model, ref = pair(backend_name, top_k, normalization, positional)
    assert [p.name for p in model.parameters()] == [p.name for p in ref.parameters()]
    assert common.parameter_count(model) == common.parameter_count(ref)
    x = common.tokens_np(4, 5, 7, seed = 3)
    y = common.tokens_np(4, 5, 7, seed = 4)
    common.assert_close(model.forward(x, training = False), common.to_np(ref.forward(x, training = False)), ATOL, 'logits')
    got  = common.int_grads(model, x, y)
    want = common.int_grads(ref, x, y)
    assert abs(got[0] - want[0]) <= ATOL, (got[0], want[0])
    assert sorted(got[1]) == sorted(want[1]) == sorted(p.name for p in model.parameters())
    for name in want[1]:
        common.assert_close(got[1][name], want[1][name], ATOL, name)
    assert any(np.any(g != 0) for g in got[1].values())
    gates = [g for n, g in got[1].items() if '/feed_forward/gate/' in n]
    assert len(gates) == 4 and any(np.any(g != 0) for g in gates)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('mode', ['manual', 'auto'])
def test_ac04_the_equivalence_holds_in_auto_mode_too(backend_name, mode):
    """AC-04: the same comparison (expert_top_k = 2, layer norm, learned positions) in both differentiation modes on both backends."""
    model, ref = pair(backend_name, 2, 'layer', 'learned', mode)
    x = common.tokens_np(4, 5, 7, seed = 6)
    y = common.tokens_np(4, 5, 7, seed = 7)
    common.assert_close(model.forward(x, training = False), common.to_np(ref.forward(x, training = False)), ATOL, 'logits')
    got, want = common.int_grads(model, x, y), common.int_grads(ref, x, y)
    for name in want[1]:
        common.assert_close(got[1][name], want[1][name], ATOL, name)


def test_ac04_dropout_with_the_same_seed_gives_the_same_training_pass():
    """AC-04 / section 8: with dropout = 0.25 and the same B.seed before each pass, the training-mode logits of the GPT and of the hand-assembled
    Sequential (which has the Dropout layer and the blocks' dropout) are equal within 1e-10, and the inference-mode logits too."""
    model, ref = pair('numpy', 2, 'layer', 'learned', dropout = 0.25)
    assert len(model.layers) == len(ref.layers) == 7
    x = common.tokens_np(4, 5, 7, seed = 3)
    common.assert_close(model.forward(x, training = False), common.to_np(ref.forward(x, training = False)), ATOL, 'inference')
    from ztlearn import backend as B
    B.seed(5)
    a = common.to_np(model.forward(x, training = True))
    B.seed(5)
    b = common.to_np(ref.forward(x, training = True))
    common.assert_close(a, b, ATOL, 'training')
    assert not np.allclose(a, common.to_np(model.forward(x, training = False)), atol = 1e-6)


@pytest.mark.parametrize('experts, top_k', [(1, None), (1, 1), (4, 1), (4, 4)])
def test_ac04_edge_expert_counts(experts, top_k):
    """AC-04 / section 8: num_experts = 1, expert_top_k = 1 and expert_top_k = num_experts give the same logits and gradients as the hand-assembled
    model (numpy, within 1e-10)."""
    common.setup('numpy', 'manual', 'float64')
    args  = dict(SIZES)
    model = common.gpt_class()(num_experts = experts, expert_top_k = top_k, **args)
    ref   = common.by_hand(num_experts = experts, expert_top_k = top_k, **args)
    for m in (model, ref):
        m.compile(loss = 'sparse_categorical_crossentropy', optimizer = common.optimizer())
    common.seed_random(model, 17, 0.6)
    common.copy_by_position(model, ref)
    x, y = common.tokens_np(3, 5, 7, seed = 8), common.tokens_np(3, 5, 7, seed = 9)
    common.assert_close(model.forward(x), common.to_np(ref.forward(x)), ATOL, 'logits')
    got, want = common.int_grads(model, x, y), common.int_grads(ref, x, y)
    for name in want[1]:
        common.assert_close(got[1][name], want[1][name], ATOL, name)


def test_ac04_the_experts_change_the_model_and_units_and_activation_reach_the_experts():
    """AC-04 (control and section 4): with units = 8 and activation = 'relu' the GPT equals the hand-assembled model that gives
    MixtureOfExperts(units = 8, activation = 'relu'); it differs from the same weights under the default activation, so the arguments are used."""
    common.setup('numpy', 'manual', 'float64')
    args  = dict(SIZES, activation = 'relu')
    model = common.gpt_class()(num_experts = 2, **args)
    ref   = common.by_hand(num_experts = 2, **args)
    other = common.by_hand(num_experts = 2, **dict(SIZES))     # gelu experts
    common.seed_random(model, 3, 0.8)
    common.copy_by_position(model, ref)
    common.copy_by_position(model, other)
    x = common.tokens_np(3, 5, 7, seed = 8)
    common.assert_close(model.forward(x), common.to_np(ref.forward(x)), ATOL, 'logits')
    assert not np.allclose(common.to_np(model.forward(x)), common.to_np(other.forward(x)), atol = 1e-4)
