# -*- coding: utf-8 -*-
"""FEAT-011 AC-10: every error case of spec section 9 raises ValueError with the stated content:

- TiedDense(source) when source is not an Embedding instance: at construction, the message names `source`;
- TiedDense.build when the source has not been built, and when the last axis of the input shape is not source.output_dim (the message gives
  both sizes);
- GPT(..., tie_weights = x) when x is not a bool: the message names `tie_weights`, and the error comes before any layer is added.
'Before any layer is added' is tested through what can be seen from outside, as in FEAT-010: the error comes for a bad tie_weights even when every
other argument is valid, comes before the errors that the layers raise when the blocks are built (units, dropout, activation), is the same message
whatever num_layers is, and a failed construction leaves nothing behind (the next model of the same prefix is named from 1)."""

import numpy as np
import pytest

import f11common as common


def build_gpt(**overrides):
    args = dict(vocab_size = 10, max_length = 8, embedding_dim = 16, num_layers = 2, num_heads = 4)
    args.update(overrides)
    return common.gpt_class()(**args)


def message(**overrides):
    with pytest.raises(ValueError) as info:
        build_gpt(**overrides)
    return str(info.value)


# ------------------------------------------------------------------ TiedDense(source)

def not_an_embedding():
    from ztlearn.dl.layers import Dense, PositionalEmbedding, Layer
    from ztlearn.dl.layers import Embedding
    return [Dense(3), PositionalEmbedding(5), None, 'embedding_1', 5, np.zeros((4, 3)), Embedding, [Embedding(5, 3)], object()]


@pytest.mark.parametrize('index', range(9))
def test_ac10_the_constructor_refuses_a_source_that_is_not_an_embedding(index):
    """AC-10 / section 9: TiedDense(x) raises ValueError that names `source` when x is a Dense layer, another layer, None, a string, a number,
    an array, the class Embedding itself (not an instance), a list holding an Embedding or any object; with a valid source it builds."""
    common.setup('numpy', 'manual', 'float32')
    bad = not_an_embedding()[index]
    with pytest.raises(ValueError) as info:
        common.tied_class()(bad)
    assert 'source' in str(info.value)


def test_ac10_the_constructor_accepts_an_embedding_before_it_is_built():
    """AC-10 (control): TiedDense(Embedding(5, 3)) with an Embedding that is not built yet does not raise at construction (the check of the
    source's weights is in build)."""
    from ztlearn.dl.layers import Embedding
    common.setup('numpy', 'manual', 'float32')
    layer = common.tied_class()(Embedding(5, 3, input_length = 4))
    assert layer.parameters() == []


def test_ac10_the_source_given_by_keyword_is_checked_too():
    """AC-10: TiedDense(source = 3) raises ValueError that names `source`."""
    common.setup('numpy', 'manual', 'float32')
    with pytest.raises(ValueError) as info:
        common.tied_class()(source = 3)
    assert 'source' in str(info.value)


# ------------------------------------------------------------------ TiedDense.build

def test_ac10_build_refuses_a_source_that_has_not_been_built():
    """AC-10 / section 9: TiedDense(Embedding(10, 4)).build((5, 4)) raises ValueError (the Embedding has no weights yet); after the Embedding is
    built the same layer builds."""
    from ztlearn.dl.layers import Embedding
    common.setup('numpy', 'manual', 'float32')
    emb   = Embedding(10, 4, input_length = 5)
    layer = common.tied_class()(emb)
    with pytest.raises(ValueError):
        layer.build((5, 4))
    emb.weight_initializer = 'he_uniform'
    emb.build((5,))
    layer.build((5, 4))
    assert tuple(layer.output_shape) == (5, 10)


def test_ac10_adding_a_tied_layer_whose_source_is_not_in_the_model_yet_raises():
    """AC-10 / section 9 / section 4 ('must come after its source'): in a Sequential, adding TiedDense(Embedding(10, 4)) with an Embedding that
    was never built (it was not added before) raises ValueError, and nothing is left in the model's layer list."""
    from ztlearn.dl.layers import Embedding, Dense
    from ztlearn.dl.models import Sequential
    common.setup('numpy', 'manual', 'float32')
    model = Sequential()
    model.add(Dense(4, input_shape = (5, 4)))
    with pytest.raises(ValueError):
        model.add(common.tied_class()(Embedding(10, 4, input_length = 5)))
    assert [l.name for l in model.layers] == ['dense_1']


@pytest.mark.parametrize('input_shape', [(5, 17), (17,), (2, 5, 17), (5, 4, 1)], ids = ['rank3', 'rank2', 'rank4', 'one-more-axis'])
def test_ac10_build_refuses_an_input_whose_last_axis_is_not_the_embedding_width_and_gives_both_sizes(input_shape):
    """AC-10 / section 9: with an Embedding of width 13, build on an input shape whose last axis is 17 (or 1) raises ValueError whose message
    gives both sizes (13 and the size found)."""
    from ztlearn.dl.layers import Embedding
    common.setup('numpy', 'manual', 'float32')
    _, emb = common.build_embedding(10, 13, 5)
    layer  = common.tied_class()(emb)
    with pytest.raises(ValueError) as info:
        layer.build(input_shape)
    text = str(info.value)
    assert '13' in text and str(input_shape[-1]) in text, text


def test_ac10_a_model_with_a_layer_of_the_wrong_width_between_raises_with_both_sizes():
    """AC-10: Sequential of Embedding(10, 4), Dense(7), then TiedDense on the embedding: adding the TiedDense raises ValueError that gives 4
    and 7; the model keeps its two layers."""
    from ztlearn.dl.layers import Embedding, Dense
    from ztlearn.dl.models import Sequential
    common.setup('numpy', 'manual', 'float32')
    model = Sequential()
    emb   = Embedding(10, 4, input_length = 5)
    model.add(emb)
    model.add(Dense(7))
    with pytest.raises(ValueError) as info:
        model.add(common.tied_class()(emb))
    text = str(info.value)
    assert '4' in text and '7' in text, text
    assert len(model.layers) == 2


def test_ac10_a_failed_build_leaves_the_layer_usable_after_the_error_is_fixed():
    """AC-10: after a refused build (wrong width) the same layer builds with the right width and then computes x @ E^T."""
    common.setup('numpy', 'manual', 'float64')
    _, emb = common.build_embedding(10, 4, 5)
    layer  = common.tied_class()(emb)
    with pytest.raises(ValueError):
        layer.build((5, 9))
    layer.build((5, 4))
    x = np.sin(np.arange(40, dtype = np.float64)).reshape(2, 5, 4)
    common.assert_close(layer.forward(common.arr(x), False), x @ common.to_np(emb.weights.value).T, 1e-12, 'forward')


# ------------------------------------------------------------------ GPT(tie_weights = x)

BAD = [1, 0, 2, 'yes', 'True', '', None, 1.0, 0.0, [True], (True,), {'a': 1}]
BAD_IDS = [repr(b) for b in BAD]


@pytest.mark.parametrize('bad', BAD, ids = BAD_IDS)
def test_ac10_tie_weights_must_be_a_bool(bad):
    """AC-10 / section 9: tie_weights of 1, 0, 2, 'yes', 'True', '', None, 1.0, 0.0, [True], (True,) and a dict (anything that is not a bool,
    the integers 0 and 1 included) raises ValueError that names tie_weights, with every other argument valid."""
    common.setup('numpy', 'manual', 'float32')
    assert 'tie_weights' in message(tie_weights = bad)


def test_ac10_the_two_bools_are_accepted():
    """AC-10 (control): True and False build a model and the attribute holds the value."""
    common.setup('numpy', 'manual', 'float32')
    for value in (True, False):
        assert build_gpt(tie_weights = value).tie_weights is value


@pytest.mark.parametrize('bad', ['yes', 1, None], ids = ['string', 'int', 'none'])
@pytest.mark.parametrize('num_layers', [1, 2, 5])
def test_ac10_the_same_message_whatever_num_layers_is(bad, num_layers):
    """AC-10: for each bad tie_weights the message is the same string for num_layers 1, 2 and 5: it is raised before the loop that adds the
    blocks (it does not depend on how many blocks would have been built)."""
    common.setup('numpy', 'manual', 'float32')
    assert message(num_layers = num_layers, tie_weights = bad) == message(num_layers = 1, tie_weights = bad)


@pytest.mark.parametrize('later', [dict(units = 0), dict(units = -3), dict(dropout = 1.5), dict(dropout = -0.1), dict(activation = 'nope'),
                                   dict(units = 2.5)], ids = ['units-zero', 'units-negative', 'dropout-high', 'dropout-negative', 'activation', 'units-float'])
def test_ac10_a_bad_tie_weights_is_reported_before_the_errors_of_the_layers_that_come_later(later):
    """AC-10: with an argument that the blocks reject when they are built (units, dropout, activation: errors that arise after the embedding
    and positional layers are added) and a bad tie_weights, the error names tie_weights (it comes before the later error)."""
    common.setup('numpy', 'manual', 'float32')
    name = next(iter(later))
    text = message(tie_weights = 'yes', **later)
    assert 'tie_weights' in text and name not in text.replace('tie_weights', '')


@pytest.mark.parametrize('later, name', [(dict(units = 0), 'units'), (dict(dropout = 1.5), 'dropout'), (dict(activation = 'nope'), 'activation'),
                                         (dict(units = 2.5), 'units')])
def test_ac10_a_valid_tie_weights_leaves_the_other_errors_in_place(later, name):
    """AC-10 (control): with tie_weights = True, a bad units, dropout or activation still raises ValueError that names that argument."""
    common.setup('numpy', 'manual', 'float32')
    assert name in message(tie_weights = True, **later)


def test_ac10_the_other_checks_of_gpt_still_apply_with_tie_weights():
    """AC-10 (control): heads that do not divide the width, an unknown positional or normalization and a bad size still raise ValueError when
    tie_weights is True."""
    common.setup('numpy', 'manual', 'float32')
    with pytest.raises(ValueError):
        build_gpt(num_heads = 3, tie_weights = True)
    for name, bad in (('positional', 'foo'), ('normalization', 'batch'), ('num_layers', 0), ('vocab_size', -1)):
        assert name in message(tie_weights = True, **{name: bad})


def test_ac10_a_bad_tie_weights_with_a_prefix_and_other_options_that_would_otherwise_build_still_raises():
    """AC-10: a model that would build without error (valid sizes, a layer_prefix, dropout, rms, sinusoidal positions, experts) raises the
    ValueError of a bad tie_weights all the same."""
    common.setup('numpy', 'manual', 'float32')
    for extra in (dict(layer_prefix = 'x_'), dict(dropout = 0.2), dict(normalization = 'rms'), dict(positional = 'sinusoidal'),
                  dict(model_name = 'm', init_method = 'he_normal'), dict(units = 8, activation = 'relu'), dict(num_experts = 2, expert_top_k = 1)):
        assert 'tie_weights' in message(tie_weights = 1, **extra)


def test_ac10_a_failed_construction_leaves_nothing_behind():
    """AC-10: after the ValueError of a bad tie_weights with layer_prefix 'p_' the next model with the same prefix and valid arguments is built
    normally: its layers are named p_embedding_1, ... p_transformerblock_2, p_layernormalization_1, p_tieddense_1 (and p_dense_1 untied), and
    its parameter names are those of the layers, so nothing of the failed model (no half-built layer list, no name counter) remains."""
    common.setup('numpy', 'manual', 'float32')
    for bad in ('yes', 1, None, 0.0):
        with pytest.raises(ValueError):
            build_gpt(layer_prefix = 'p_', tie_weights = bad)
    tied = build_gpt(layer_prefix = 'p_', tie_weights = True)
    assert [l.name for l in tied.layers] == ['p_embedding_1', 'p_positionalembedding_1', 'p_transformerblock_1', 'p_transformerblock_2',
                                             'p_layernormalization_1', 'p_tieddense_1']
    assert sorted(p.name for p in tied.parameters()) == common.expected_names(2, None, prefix = 'p_', tie = True)
    tied.compile(optimizer = common.optimizer())
    plain = build_gpt(layer_prefix = 'p_')
    assert [l.name for l in plain.layers][-1] == 'p_dense_1'
    assert sorted(p.name for p in plain.parameters()) == common.expected_names(2, None, prefix = 'p_', tie = False)
