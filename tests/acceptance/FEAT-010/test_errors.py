# -*- coding: utf-8 -*-
"""FEAT-010 AC-07: every error case of spec section 9: ValueError whose message names the argument, at construction and before any layer is
added. 'Before any layer is added' is tested through what can be seen from outside: the error comes for bad expert arguments even when every
other argument is valid, comes before the errors that the layers raise when the blocks are built (units, dropout, activation), is the same
message whatever num_layers is, and a failed construction leaves nothing behind (the next model of the same prefix is named from 1)."""

import numpy as np
import pytest

import f10common as common


def build(**overrides):
    args = dict(vocab_size = 10, max_length = 8, embedding_dim = 16, num_layers = 2, num_heads = 4)
    args.update(overrides)
    return common.gpt_class()(**args)


def message(**overrides):
    with pytest.raises(ValueError) as info:
        build(**overrides)
    return str(info.value)


BAD_EXPERTS = [0, -1, -5, True, False, 2.5, 3.0, '3', [3]]
BAD_TOP_K   = [0, -1, True, False, 1.5, 2.0, '2', [2]]


@pytest.mark.parametrize('bad', BAD_EXPERTS, ids = [repr(b) for b in BAD_EXPERTS])
def test_ac07_num_experts_must_be_none_or_an_integer_of_at_least_1(bad):
    """AC-07 / section 9: num_experts of 0, -1, -5, True, False (a bool is not accepted), 2.5, 3.0, '3' and [3] raises ValueError that names
    num_experts, with every other argument valid."""
    common.setup('numpy', 'manual', 'float32')
    assert 'num_experts' in message(num_experts = bad)


@pytest.mark.parametrize('bad', BAD_TOP_K, ids = [repr(b) for b in BAD_TOP_K])
def test_ac07_expert_top_k_must_be_none_or_an_integer_of_at_least_1(bad):
    """AC-07 / section 9: with num_experts = 3, expert_top_k of 0, -1, True, False (a bool is not accepted), 1.5, 2.0, '2' and [2] raises
    ValueError that names expert_top_k."""
    common.setup('numpy', 'manual', 'float32')
    assert 'expert_top_k' in message(num_experts = 3, expert_top_k = bad)


@pytest.mark.parametrize('experts, top_k', [(3, 4), (3, 100), (1, 2), (4, 5)])
def test_ac07_expert_top_k_larger_than_num_experts(experts, top_k):
    """AC-07 / section 9: expert_top_k above num_experts raises ValueError that names expert_top_k."""
    common.setup('numpy', 'manual', 'float32')
    assert 'expert_top_k' in message(num_experts = experts, expert_top_k = top_k)


@pytest.mark.parametrize('top_k', [1, 2, 8, 0, -1, True])
def test_ac07_expert_top_k_without_num_experts(top_k):
    """AC-07 / section 9: expert_top_k given while num_experts is None raises ValueError that names expert_top_k (a valid-looking value, a
    zero, a negative one and a bool alike)."""
    common.setup('numpy', 'manual', 'float32')
    assert 'expert_top_k' in message(expert_top_k = top_k)
    assert 'expert_top_k' in message(num_experts = None, expert_top_k = top_k)


@pytest.mark.parametrize('overrides', [dict(num_experts = 0), dict(num_experts = -1), dict(num_experts = True), dict(num_experts = 2.5),
                                       dict(num_experts = 3, expert_top_k = 4), dict(num_experts = 3, expert_top_k = 0), dict(expert_top_k = 2)],
                         ids = ['zero', 'negative', 'bool', 'float', 'top-above', 'top-zero', 'top-without'])
@pytest.mark.parametrize('num_layers', [1, 2, 5])
def test_ac07_the_same_message_whatever_num_layers_is(overrides, num_layers):
    """AC-07: for each bad expert argument the message is the same string for num_layers 1, 2 and 5: it is raised before the loop that adds
    the blocks (it does not depend on how many blocks would have been built)."""
    common.setup('numpy', 'manual', 'float32')
    assert message(num_layers = num_layers, **overrides) == message(num_layers = 1, **overrides)


@pytest.mark.parametrize('later', [dict(units = 0), dict(units = -3), dict(dropout = 1.5), dict(dropout = -0.1), dict(activation = 'nope'),
                                   dict(units = 2.5)], ids = ['units-zero', 'units-negative', 'dropout-high', 'dropout-negative', 'activation', 'units-float'])
def test_ac07_a_bad_expert_argument_is_reported_before_the_errors_of_the_layers_that_come_later(later):
    """AC-07: with an argument that the blocks reject when they are built (units, dropout, activation: errors that arise after the embedding
    and positional layers are added) and a bad num_experts, the error names num_experts; with a bad expert_top_k (num_experts valid) it names
    expert_top_k; in both cases it comes before the later error."""
    common.setup('numpy', 'manual', 'float32')
    name = next(iter(later))
    assert 'num_experts' in message(num_experts = 0, **later)
    assert 'expert_top_k' in message(num_experts = 3, expert_top_k = 9, **later)
    assert 'expert_top_k' in message(expert_top_k = 2, **later)
    assert name not in message(num_experts = 0, **later).replace('num_experts', '')


@pytest.mark.parametrize('later, name', [(dict(units = 0), 'units'), (dict(dropout = 1.5), 'dropout'), (dict(activation = 'nope'), 'activation'),
                                         (dict(units = 2.5), 'units')])
def test_ac07_valid_expert_arguments_leave_the_other_errors_in_place(later, name):
    """AC-07 (control): with valid num_experts and expert_top_k, a bad units, dropout or activation still raises ValueError that names that
    argument (the experts are configured with them)."""
    common.setup('numpy', 'manual', 'float32')
    assert name in message(num_experts = 3, expert_top_k = 2, **later)


def test_ac07_the_other_checks_of_gpt_still_apply_with_experts():
    """AC-07 (control): heads that do not divide the width, an unknown positional or normalization and a bad size still raise ValueError when
    the expert arguments are valid."""
    common.setup('numpy', 'manual', 'float32')
    with pytest.raises(ValueError):
        build(num_heads = 3, num_experts = 2)
    for name, bad in (('positional', 'foo'), ('normalization', 'batch'), ('num_layers', 0), ('vocab_size', -1)):
        assert name in message(num_experts = 2, **{name: bad})


def test_ac07_valid_values_are_accepted():
    """AC-07 (control): None and None, 1 and None, 1 and 1, 5 and 5, 5 and 1 build a model."""
    common.setup('numpy', 'manual', 'float32')
    for experts, top_k in ((None, None), (1, None), (1, 1), (5, 5), (5, 1), (5, 3)):
        model = build(num_experts = experts, expert_top_k = top_k)
        assert (model.num_experts, model.expert_top_k) == (experts, top_k)


def test_ac07_a_failed_construction_leaves_nothing_behind():
    """AC-07: after the ValueError of a bad num_experts with layer_prefix 'p_' the next model with the same prefix and valid arguments is built
    normally: its layers are named p_embedding_1, ... p_transformerblock_1, 2 ..., and its parameter names are those of the layers, so
    nothing of the failed model (no half-built layer list, no name counter) remains."""
    common.setup('numpy', 'manual', 'float32')
    for bad in (dict(num_experts = 0), dict(num_experts = 2, expert_top_k = 3), dict(expert_top_k = 1)):
        with pytest.raises(ValueError):
            build(layer_prefix = 'p_', **bad)
    model = build(layer_prefix = 'p_', num_experts = 2)
    assert [l.name for l in model.layers] == ['p_embedding_1', 'p_positionalembedding_1', 'p_transformerblock_1', 'p_transformerblock_2',
                                              'p_layernormalization_1', 'p_dense_1']
    assert sorted(p.name for p in model.parameters()) == common.expected_names(2, 2, prefix = 'p_')
    model.compile(optimizer = common.optimizer())


def test_ac07_a_bad_expert_argument_with_a_prefix_that_would_otherwise_build_still_raises():
    """AC-07: a model that would build without error (valid sizes, a layer_prefix, dropout, rms, sinusoidal positions) raises the ValueError of
    a bad expert argument all the same: the arguments are checked on their own, whatever the other options are."""
    common.setup('numpy', 'manual', 'float32')
    for extra in (dict(layer_prefix = 'x_'), dict(dropout = 0.2), dict(normalization = 'rms'), dict(positional = 'sinusoidal'),
                  dict(model_name = 'm', init_method = 'he_normal'), dict(units = 8, activation = 'relu')):
        assert 'num_experts' in message(num_experts = 0, **extra)
        assert 'expert_top_k' in message(num_experts = 2, expert_top_k = 3, **extra)


def test_ac07_numpy_integers_are_integers_and_the_boundary_values_build():
    """AC-07 (control, interpretation as in AC-01): np.int64 values are accepted; expert_top_k equal to num_experts and 1 are accepted."""
    common.setup('numpy', 'manual', 'float32')
    build(num_experts = np.int64(3), expert_top_k = np.int64(3))
    build(num_experts = np.int32(1), expert_top_k = np.int32(1))
