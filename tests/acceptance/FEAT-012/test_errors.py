# -*- coding: utf-8 -*-
"""FEAT-012 AC-09: every error case of spec section 9 raises ValueError with the stated content:

- MultiHeadAttention(..., rotary = x) and TransformerBlock(..., rotary = x) when x is not a bool: at construction, the message names `rotary`;
- building a MultiHeadAttention (or a block, or a model) with rotary = True whose head size is odd: the message gives the head size;
- GPT(..., positional = x) when x is not one of the three names: the message names `positional` and the three values;
- GPT(..., positional = 'rotary') when embedding_dim / num_heads is odd: before any layer is added, the message names the head size.
'Before any layer is added' is tested through what can be seen from outside, as in FEAT-010 and FEAT-011: the error comes even when every other
argument is valid, before the errors that the layers raise when the blocks are built (units, dropout, activation), is the same message whatever
num_layers is, and a failed construction leaves nothing behind (the next model of the same prefix is named from 1)."""

import re

import pytest

import f12common as common

BAD = [1, 0, 2, 'yes', 'True', '', None, 1.0, 0.0, [True], (True,), {'a': 1}]
BAD_IDS = [repr(b) for b in BAD]


def build_gpt(**overrides):
    args = dict(vocab_size = 10, max_length = 8, embedding_dim = 16, num_layers = 2, num_heads = 4)
    args.update(overrides)
    return common.gpt_class()(**args)


def message(**overrides):
    with pytest.raises(ValueError) as info:
        build_gpt(**overrides)
    return str(info.value)


def has_number(text, number):
    return re.search(r'(?<![0-9.])' + str(number) + r'(?![0-9.])', text) is not None


# ------------------------------------------------------------------ rotary = x

@pytest.mark.parametrize('bad', BAD, ids = BAD_IDS)
def test_ac09_multi_head_attention_refuses_a_rotary_that_is_not_a_bool(bad):
    """AC-09 / section 9: MultiHeadAttention(2, rotary = x) raises ValueError that names rotary at construction for 1, 0, 2, 'yes', 'True',
    '', None, 1.0, 0.0, [True], (True,) and a dict (the integers 0 and 1 included); causal and num_heads errors are as before."""
    from ztlearn.dl.layers import MultiHeadAttention
    common.setup('numpy', 'manual', 'float32')
    with pytest.raises(ValueError) as info:
        MultiHeadAttention(2, rotary = bad)
    assert 'rotary' in str(info.value)


@pytest.mark.parametrize('bad', BAD, ids = BAD_IDS)
def test_ac09_transformer_block_refuses_a_rotary_that_is_not_a_bool_at_construction(bad):
    """AC-09 / section 9: TransformerBlock(2, rotary = x) raises ValueError that names rotary at construction (not at build) for the same
    values."""
    from ztlearn.dl.layers import TransformerBlock
    common.setup('numpy', 'manual', 'float32')
    with pytest.raises(ValueError) as info:
        TransformerBlock(2, rotary = bad)
    assert 'rotary' in str(info.value)


def test_ac09_the_two_bools_are_accepted_and_the_other_checks_remain():
    """AC-09 (control): True and False build both layers; the old checks (num_heads, causal, dropout) still raise with rotary given."""
    from ztlearn.dl.layers import MultiHeadAttention, TransformerBlock
    common.setup('numpy', 'manual', 'float32')
    for value in (True, False):
        assert MultiHeadAttention(2, rotary = value).rotary is value and TransformerBlock(2, rotary = value).rotary is value
    for call in (lambda: MultiHeadAttention(0, rotary = True), lambda: MultiHeadAttention(2, causal = 1, rotary = True),
                 lambda: TransformerBlock(2, dropout = 1.5, rotary = True), lambda: TransformerBlock(2, causal = 'x', rotary = True)):
        with pytest.raises(ValueError):
            call()


# ------------------------------------------------------------------ odd head size at build

ODD = [(6, 2, 3), (10, 2, 5), (14, 2, 7), (3, 1, 3), (15, 3, 5), (2, 2, 1)]
ODD_IDS = ['6/2', '10/2', '14/2', '3/1', '15/3', '2/2']


@pytest.mark.parametrize('features, heads, size', ODD, ids = ODD_IDS)
def test_ac09_building_a_rotary_attention_with_an_odd_head_size_raises_and_gives_the_size(features, heads, size):
    """AC-09 / section 9: MultiHeadAttention(heads, rotary = True).build((6, features)) with features / heads odd raises ValueError whose
    message contains the head size; the same layer with rotary = False builds."""
    from ztlearn.dl.layers import MultiHeadAttention
    common.setup('numpy', 'manual', 'float32')
    with pytest.raises(ValueError) as info:
        MultiHeadAttention(heads, rotary = True).build((6, features))
    assert has_number(str(info.value), size), str(info.value)
    MultiHeadAttention(heads, rotary = False).build((6, features))
    MultiHeadAttention(heads).build((6, features))


@pytest.mark.parametrize('features, heads, size', ODD, ids = ODD_IDS)
def test_ac09_building_a_rotary_block_or_adding_it_to_a_model_with_an_odd_head_size_raises(features, heads, size):
    """AC-09 / section 9: TransformerBlock(heads, rotary = True) built for features with an odd head size raises ValueError that gives the
    head size, directly and through Sequential.add; the same block without rotary builds."""
    from ztlearn.dl.layers import TransformerBlock, Dense
    from ztlearn.dl.models import Sequential
    common.setup('numpy', 'manual', 'float32')
    with pytest.raises(ValueError) as info:
        TransformerBlock(heads, rotary = True).build((6, features))
    assert has_number(str(info.value), size), str(info.value)
    model = Sequential()
    model.add(Dense(features, input_shape = (6, features)))
    with pytest.raises(ValueError) as info:
        model.add(TransformerBlock(heads, rotary = True))
    assert has_number(str(info.value), size), str(info.value)
    TransformerBlock(heads).build((6, features))


@pytest.mark.parametrize('features, heads', [(8, 2), (8, 4), (6, 1), (12, 3), (2, 1)])
def test_ac09_an_even_head_size_builds(features, heads):
    """AC-09 (control): head sizes 4, 2, 6, 4 and 2 build with rotary = True (head size 2 is the smallest; one head is allowed)."""
    from ztlearn.dl.layers import MultiHeadAttention
    common.setup('numpy', 'manual', 'float32')
    layer = MultiHeadAttention(heads, rotary = True)
    layer.build((6, features))
    assert len(layer.parameters()) == 8


# ------------------------------------------------------------------ GPT(positional = x)

BAD_POSITIONAL = ['rope', 'Rotary', 'ROTARY', '', None, 1, ['rotary'], 'learned ', 'sinusoid', True]
BAD_POSITIONAL_IDS = [repr(b) for b in BAD_POSITIONAL]


@pytest.mark.parametrize('bad', BAD_POSITIONAL, ids = BAD_POSITIONAL_IDS)
def test_ac09_an_unknown_positional_names_the_argument_and_the_three_values(bad):
    """AC-09 / section 9: positional = x for x outside 'learned', 'sinusoidal', 'rotary' raises ValueError whose message names positional
    and all three values, with every other argument valid."""
    common.setup('numpy', 'manual', 'float32')
    text = message(positional = bad)
    listed = text.replace(repr(bad), '')       # the echo of the bad value does not count as naming a choice
    assert 'positional' in text and all(v in listed for v in ('learned', 'sinusoidal', 'rotary')), text


def test_ac09_the_three_values_are_accepted():
    """AC-09 (control): the three names build a model."""
    common.setup('numpy', 'manual', 'float32')
    for value in ('learned', 'sinusoidal', 'rotary'):
        assert build_gpt(positional = value) is not None


@pytest.mark.parametrize('embedding_dim, heads, size', [(12, 4, 3), (10, 2, 5), (6, 6, 1), (14, 2, 7), (9, 3, 3)])
def test_ac09_a_rotary_gpt_with_an_odd_head_size_raises_and_names_it(embedding_dim, heads, size):
    """AC-09 / section 9: positional = 'rotary' with embedding_dim / num_heads odd raises ValueError whose message gives the head size; the
    models with 'learned' and 'sinusoidal' of the same sizes build."""
    common.setup('numpy', 'manual', 'float32')
    text = message(positional = 'rotary', embedding_dim = embedding_dim, num_heads = heads)
    assert has_number(text, size), text
    for other in ('learned', 'sinusoidal'):
        build_gpt(positional = other, embedding_dim = embedding_dim, num_heads = heads)


@pytest.mark.parametrize('num_layers', [1, 2, 5])
def test_ac09_the_odd_head_size_message_is_the_same_whatever_num_layers_is(num_layers):
    """AC-09: the message of the odd head size does not depend on num_layers 1, 2 and 5 (it is raised before the loop that adds the blocks)."""
    common.setup('numpy', 'manual', 'float32')
    one = message(positional = 'rotary', embedding_dim = 12, num_heads = 4, num_layers = 1)
    assert message(positional = 'rotary', embedding_dim = 12, num_heads = 4, num_layers = num_layers) == one


@pytest.mark.parametrize('later, name', [(dict(units = 0), 'units'), (dict(units = -3), 'units'), (dict(dropout = 1.5), 'dropout'),
                                         (dict(activation = 'nope'), 'activation'), (dict(units = 2.5), 'units')],
                         ids = ['units-zero', 'units-negative', 'dropout-high', 'activation', 'units-float'])
def test_ac09_the_odd_head_size_is_reported_before_the_errors_of_the_layers_that_come_later(later, name):
    """AC-09: with an argument that the blocks reject when they are built (units, dropout, activation: errors that arise after the
    embedding is added) and an odd head size with 'rotary', the error gives the head size and does not name the later argument (it comes
    before the later error); with an even head size the later error is still raised and names its argument (control)."""
    common.setup('numpy', 'manual', 'float32')
    text = message(positional = 'rotary', embedding_dim = 12, num_heads = 4, **later)
    assert has_number(text, 3) and name not in text, text
    assert name in message(positional = 'rotary', **later)


def test_ac09_the_other_checks_of_gpt_still_apply_with_rotary():
    """AC-09 (control): heads that do not divide the width, an unknown normalization and a bad size still raise ValueError naming the
    argument when positional is 'rotary'."""
    common.setup('numpy', 'manual', 'float32')
    with pytest.raises(ValueError):
        build_gpt(num_heads = 3, positional = 'rotary')
    for name, bad in (('normalization', 'batch'), ('num_layers', 0), ('vocab_size', -1), ('tie_weights', 1)):
        assert name in message(positional = 'rotary', **{name: bad})


def test_ac09_a_failed_construction_leaves_nothing_behind():
    """AC-09: after the ValueError of a bad positional and of an odd head size, both with layer_prefix 'p_', the next model with the same
    prefix and valid arguments is built normally: its layers are named p_embedding_1, p_transformerblock_1, p_transformerblock_2,
    p_layernormalization_1, p_dense_1 (and p_tieddense_1 when tied), and its parameter names are those of the layers (no half-built layer
    list, no name counter remains)."""
    common.setup('numpy', 'manual', 'float32')
    for overrides in (dict(positional = 'rope'), dict(positional = None), dict(positional = 'rotary', embedding_dim = 12, num_heads = 4)):
        with pytest.raises(ValueError):
            build_gpt(layer_prefix = 'p_', **overrides)
    model = build_gpt(layer_prefix = 'p_', positional = 'rotary')
    assert [l.name for l in model.layers] == ['p_embedding_1', 'p_transformerblock_1', 'p_transformerblock_2', 'p_layernormalization_1', 'p_dense_1']
    assert sorted(p.name for p in model.parameters()) == common.expected_names(2, None, 'rotary', prefix = 'p_')
    model.compile(optimizer = common.optimizer())
    tied = build_gpt(layer_prefix = 'p_', positional = 'rotary', tie_weights = True)
    assert [l.name for l in tied.layers][-1] == 'p_tieddense_1'
    assert sorted(p.name for p in tied.parameters()) == common.expected_names(2, None, 'rotary', prefix = 'p_', tie = True)


def test_ac09_a_failed_layer_build_leaves_the_model_without_the_layer():
    """AC-09: adding a rotary block with an odd head size to a Sequential raises ValueError and leaves the layer list as it was, and the
    next valid block is named transformerblock_1."""
    from ztlearn.dl.layers import TransformerBlock, Dense
    from ztlearn.dl.models import Sequential
    common.setup('numpy', 'manual', 'float32')
    model = Sequential()
    model.add(Dense(6, input_shape = (4, 6)))
    with pytest.raises(ValueError):
        model.add(TransformerBlock(2, rotary = True))
    assert [l.name for l in model.layers] == ['dense_1']
    model.add(TransformerBlock(3, rotary = True))
    assert [l.name for l in model.layers] == ['dense_1', 'transformerblock_1']
