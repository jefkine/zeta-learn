# -*- coding: utf-8 -*-
"""FEAT-014 AC-08: errors (spec section 9). All are ValueError. What is required of each message:

* constructor arguments (num_heads for both classes; units, activation, dropout, causal, normalization for DecoderBlock): the message is
  EXACTLY the message the existing class gives for the same bad value (MultiHeadAttention for num_heads, TransformerBlock for the others),
  which is what the spec says ("the message of MultiHeadAttention", "as in TransformerBlock (same errors)"). The reference messages are
  obtained here by constructing the existing classes with the same bad value.
* build with an input shape that is not a pair of two shapes of length 2: the message contains the two shapes the layer needs written
  [(T, D), (S, C)] (the substrings '(T, D)' and '(S, C)') and shows what it got (every integer of the given shape, in order, among the integers
  of the message). The layer keeps nothing registered after the failed build.
* num_heads not dividing D: exactly the message of MultiHeadAttention for the same two numbers (D is the feature size of x, not C).
* forward with inputs that is not a list or tuple of two arrays: the message contains '[x, context]'.
* forward with different batch sizes: the message contains both sizes (as whole numbers).
The messages are not looked at beyond that."""

import re

import numpy as np
import pytest

import f14common as common

BAD_HEADS  = [0, -1, 1.5, True, False, '2', None, [2]]
BAD_UNITS  = [0, -3, 2.5, True, 'x']
BAD_ACT    = ['nonexistent', 3, None]
BAD_DROP   = [-0.1, 1.0, 1.5, True, 'a']
BAD_CAUSAL = [1, 'yes', None]
BAD_NORM   = ['batch', 3, None]


def message_of(factory):
    with pytest.raises(ValueError) as caught:
        factory()
    return str(caught.value)


def ints_in(text):
    return [int(v) for v in re.findall(r'\d+', text)]


def is_subsequence(wanted, seq):
    it = iter(seq)
    return all(any(w == s for s in it) for w in wanted)


# ------------------------------------------------------------------ constructors

@pytest.mark.parametrize('cls_name', ['CrossAttention', 'DecoderBlock'])
@pytest.mark.parametrize('bad', BAD_HEADS, ids = [repr(b) for b in BAD_HEADS])
def test_ac08_num_heads_not_an_integer_of_at_least_one_is_refused_with_the_message_of_multi_head_attention(cls_name, bad):
    """AC-08: num_heads that is 0, negative, a float, a bool, a string, None or a list raises ValueError from the constructor, with the same
    message as MultiHeadAttention(bad) (a bool is refused)."""
    from ztlearn.dl import layers
    want = message_of(lambda: layers.MultiHeadAttention(bad))
    assert message_of(lambda: getattr(layers, cls_name)(bad)) == want


@pytest.mark.parametrize('cls_name', ['CrossAttention', 'DecoderBlock'])
def test_ac08_a_numpy_integer_is_a_valid_num_heads(cls_name):
    """AC-08 (control): numpy integers are integers, as for MultiHeadAttention: num_heads np.int64(2) is accepted and kept as 2."""
    from ztlearn.dl import layers
    assert getattr(layers, cls_name)(np.int64(2)).num_heads == 2


@pytest.mark.parametrize('name, bads', [('units', BAD_UNITS), ('activation', BAD_ACT), ('dropout', BAD_DROP), ('causal', BAD_CAUSAL),
                                        ('normalization', BAD_NORM)])
def test_ac08_decoder_block_arguments_are_checked_as_in_transformer_block(name, bads):
    """AC-08: for each bad value of units, activation, dropout, causal and normalization, DecoderBlock(2, name = bad) raises ValueError from
    the constructor with the same message as TransformerBlock(2, name = bad)."""
    from ztlearn.dl.layers import DecoderBlock, TransformerBlock
    for bad in bads:
        want = message_of(lambda: TransformerBlock(2, **{name: bad}))
        assert message_of(lambda: DecoderBlock(2, **{name: bad})) == want, (name, bad)


@pytest.mark.parametrize('kwargs', [dict(units = 1), dict(activation = 'relu'), dict(dropout = 0.0), dict(dropout = 0.99), dict(causal = False),
                                    dict(normalization = 'rms')])
def test_ac08_the_valid_values_are_accepted(kwargs):
    """AC-08 (control): units 1, a registered activation, dropout 0.0 and 0.99, causal False and normalization 'rms' raise nothing."""
    from ztlearn.dl.layers import DecoderBlock
    DecoderBlock(2, **kwargs)


# ------------------------------------------------------------------ build

BAD_SHAPES = {
    'single_shape'      : (5, 8),
    'one_of_two'        : [(5, 8)],
    'three_shapes'      : [(5, 8), (7, 6), (3, 2)],
    'first_length_one'  : [(5,), (7, 6)],
    'second_length_one' : [(5, 8), (7,)],
    'first_length_three': [(5, 8, 2), (7, 6)],
    'second_length_three': [(5, 8), (7, 6, 4)],
    'two_ints'          : [5, 8],
    'empty_pair'        : [(), ()],
}


@pytest.mark.parametrize('cls_name, args', [('CrossAttention', (2,)), ('DecoderBlock', (2,))])
@pytest.mark.parametrize('label', list(BAD_SHAPES))
def test_ac08_build_with_a_shape_that_is_not_a_pair_of_two_shapes_is_refused(cls_name, args, label):
    """AC-08: build with an input shape that is not a pair of two shapes of length 2 (the single shape (5, 8), one shape, three shapes, a
    shape of length 1 or 3, two integers) raises ValueError whose message names the two shapes needed, [(T, D), (S, C)], and shows what it
    got; afterwards the layer holds no parameter."""
    from ztlearn.dl import layers
    bad   = BAD_SHAPES[label]
    layer = getattr(layers, cls_name)(*args)
    text  = message_of(lambda: layer.build(bad))
    assert '(T, D)' in text and '(S, C)' in text, text
    assert is_subsequence(ints_in(str(bad)), ints_in(text)), (bad, text)
    assert layer.parameters() == []


@pytest.mark.parametrize('cls_name', ['CrossAttention', 'DecoderBlock'])
def test_ac08_adding_a_two_input_layer_to_a_sequential_fails_at_build(cls_name):
    """AC-08 / section 4 and 5: Sequential().add(layer) after a layer with output (5, 8) passes the single shape (5, 8) and fails at build with
    the ValueError above: the message names [(T, D), (S, C)] and shows (5, 8); the same for the first layer built through Sequential from a
    Dense on a (5, 8) input."""
    from ztlearn.dl import layers
    from ztlearn.dl.models import Sequential
    model = Sequential()
    model.add(layers.Dense(8, input_shape = (5, 8)))
    assert tuple(model.layers[-1].output_shape) == (5, 8)
    text = message_of(lambda: model.add(getattr(layers, cls_name)(2)))
    assert '(T, D)' in text and '(S, C)' in text and '(5, 8)' in text, text


@pytest.mark.parametrize('cls_name', ['CrossAttention', 'DecoderBlock'])
def test_ac08_adding_a_two_input_layer_to_a_stack_or_residual_fails_at_build(cls_name):
    """AC-08 / section 4: Stack and Residual chain one array: putting a two-input layer in them fails at build with ValueError (they are
    not changed)."""
    from ztlearn.dl import layers
    for container in (layers.Stack, layers.Residual):
        with pytest.raises(ValueError):
            c = container(layers.Dense(8), getattr(layers, cls_name)(2), input_shape = (5, 8))
            c.build((5, 8))


@pytest.mark.parametrize('cls_name', ['CrossAttention', 'DecoderBlock'])
@pytest.mark.parametrize('heads, shapes', [(3, [(5, 8), (7, 6)]), (3, [(5, 8), (7, 9)]), (5, [(4, 12), (4, 12)]), (16, [(2, 8), (3, 4)])])
def test_ac08_num_heads_not_dividing_d_is_refused_with_the_message_of_multi_head_attention(cls_name, heads, shapes):
    """AC-08: num_heads not dividing D (the feature size of x: the second number of the first shape; C plays no part, also when C is
    divisible) raises ValueError at build with exactly the message MultiHeadAttention(heads).build((T, D)) gives, which has both numbers."""
    from ztlearn.dl import layers
    want = message_of(lambda: layers.MultiHeadAttention(heads).build(shapes[0]))
    got  = message_of(lambda: getattr(layers, cls_name)(heads).build(shapes))
    assert got == want, (got, want)
    assert str(heads) in got and str(shapes[0][1]) in got


@pytest.mark.parametrize('heads, shapes', [(4, [(5, 8), (7, 6)]), (4, [(5, 8), (7, 13)]), (2, [(5, 8), (7, 1)])])
def test_ac08_c_need_not_be_divisible_by_the_number_of_heads(heads, shapes):
    """AC-08 / section 9: C (the feature size of the context) does not have to be divisible by num_heads and may differ from D: CrossAttention
    and DecoderBlock build and run with 4 heads on D = 8 and C = 6, 13 or 1."""
    from ztlearn.dl.layers import CrossAttention, DecoderBlock
    common.setup('numpy', 'manual', 'float64')
    for cls in (CrossAttention, DecoderBlock):
        layer = cls(heads)
        layer.build(shapes)
        x = common.formula_input((2, shapes[0][0], shapes[0][1]), 0.1)
        c = common.formula_input((2, shapes[1][0], shapes[1][1]), 0.2)
        assert common.forward_np(layer, x, c).shape == x.shape


# ------------------------------------------------------------------ forward

def built(cls_name):
    from ztlearn.dl import layers
    layer = getattr(layers, cls_name)(2)
    layer.build([(5, 8), (7, 6)])
    return layer


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('cls_name', ['CrossAttention', 'DecoderBlock'])
def test_ac08_forward_with_inputs_that_are_not_a_pair_is_refused(backend_name, cls_name):
    """AC-08: forward with a bare array, one array in a list, three arrays, an empty list, None, a dict, a numpy array stacked from two
    arrays, or a tuple of one array raises ValueError whose message says that the layer takes [x, context]."""
    common.setup(backend_name, 'manual', 'float64')
    layer = built(cls_name)
    x, c  = common.arr(common.formula_input((3, 5, 8), 0.1)), common.arr(common.formula_input((3, 7, 6), 0.2))
    same  = common.arr(common.formula_input((2, 3, 5, 8), 0.3))
    bad = {'bare_array': x, 'one_in_list': [x], 'three': [x, c, c], 'empty': [], 'none': None, 'dict': {'x': x, 'context': c},
           'stacked_array': same, 'tuple_of_one': (x,), 'a_number': 3.0, 'a_string': 'xc'}
    for label, value in bad.items():
        text = message_of(lambda: layer.forward(value, False))
        assert '[x, context]' in text, (label, text)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('cls_name', ['CrossAttention', 'DecoderBlock'])
def test_ac08_forward_with_different_batch_sizes_names_both(backend_name, cls_name):
    """AC-08: forward([x, context]) with N = 3 in x and N = 4 (and in another call N = 12 and N = 1) in the context raises ValueError whose
    message contains both batch sizes as whole numbers."""
    common.setup(backend_name, 'manual', 'float64')
    layer = built(cls_name)
    for nx, nc in ((3, 4), (12, 1), (1, 2)):
        x = common.arr(common.formula_input((nx, 5, 8), 0.1))
        c = common.arr(common.formula_input((nc, 7, 6), 0.2))
        text = message_of(lambda: layer.forward([x, c], False))
        numbers = ints_in(text)
        assert nx in numbers and nc in numbers, (nx, nc, text)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('cls_name', ['CrossAttention', 'DecoderBlock'])
def test_ac08_a_failed_forward_leaves_the_layer_usable(backend_name, cls_name):
    """AC-08: after each refused forward the layer still gives the correct result for a good pair (nothing of the bad call is kept)."""
    common.setup(backend_name, 'manual', 'float64')
    layer = built(cls_name)
    x, c  = common.formula_input((3, 5, 8), 0.1), common.formula_input((3, 7, 6), 0.2)
    good  = common.forward_np(layer, x, c)
    for bad in (common.arr(x), [common.arr(x), common.arr(common.formula_input((4, 7, 6), 0.2))]):
        with pytest.raises(ValueError):
            layer.forward(bad, False)
    np.testing.assert_array_equal(common.forward_np(layer, x, c), good)
