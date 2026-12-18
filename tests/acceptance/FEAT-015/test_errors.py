# -*- coding: utf-8 -*-
"""FEAT-015 AC-08: errors (spec section 9). Every case raises ValueError naming the argument, with the stated content, before any pass or draw
where the spec states it. What is required of each message (the wording beyond this is the implementer's):

  * the constructor errors of integers: the argument name appears in the message;
  * num_heads not dividing embedding_dim: the message names num_heads and gives both numbers;
  * positional, normalization, units, activation, dropout: the argument name appears (as for TransformerBlock);
  * EncoderDecoder built on a bad shape: the message gives the number source_length and the shape as str(tuple);
  * EncoderDecoder.forward with too few or too many tokens per row: the message gives the number received and the bound (S or S + 1 for too
    few, S + T for too many) as decimal numbers;
  * translate and seq2seq_pairs: the argument name appears in the message; translate raises before the model is run (encode and decode are
    not called) and before a number is drawn (the backend generator is not advanced);
  * seq2seq_pairs with different numbers of rows: the message names source and target and gives both numbers of rows."""

import numpy as np
import pytest

import f15common as common

BASE = dict(source_vocab = 7, target_vocab = 6, source_length = 4, embedding_dim = 8, num_layers = 1, num_heads = 2)
MODEL_BASE = dict(BASE, target_length = 3)

BAD_INTEGERS = [0, -1, 1.5, True, '3', None]
INTEGER_ARGUMENTS = ['source_vocab', 'target_vocab', 'source_length', 'embedding_dim', 'num_layers', 'num_heads']


def layer_of(**kwargs):
    from ztlearn.dl.layers import EncoderDecoder
    return EncoderDecoder(**dict(BASE, **kwargs))


def model_of(**kwargs):
    from ztlearn.dl.models import Transformer
    return Transformer(**dict(MODEL_BASE, **kwargs))


def raises_naming(call, *words):
    with pytest.raises(ValueError) as info:
        call()
    message = str(info.value)
    for word in words:
        assert str(word) in message, '{!r} is not named in: {}'.format(word, message)
    return message


def test_ac08_the_valid_base_arguments_build():
    """AC-08 (control): the arguments the error tests start from build a layer and a model without error."""
    common.setup('numpy', 'manual', 'float32')
    layer_of()
    model_of()


@pytest.mark.parametrize('make', [layer_of, model_of], ids = ['EncoderDecoder', 'Transformer'])
@pytest.mark.parametrize('name', INTEGER_ARGUMENTS)
@pytest.mark.parametrize('bad', BAD_INTEGERS, ids = ['0', '-1', '1.5', 'True', "'3'", 'None'])
def test_ac08_an_integer_argument_that_is_not_an_integer_of_at_least_1_is_refused(make, name, bad):
    """AC-08 / section 9: source_vocab, target_vocab, source_length, embedding_dim, num_layers and num_heads equal to 0, -1, 1.5, True (a bool
    is refused), a string or None raise ValueError naming the argument, from the constructor of the layer and of the model."""
    common.setup('numpy', 'manual', 'float32')
    raises_naming(lambda: make(**{name: bad}), name)


@pytest.mark.parametrize('bad', BAD_INTEGERS, ids = ['0', '-1', '1.5', 'True', "'3'", 'None'])
def test_ac08_target_length_of_the_model_is_checked_the_same_way(bad):
    """AC-08 / section 9: Transformer(target_length = 0, -1, 1.5, True, '3', None) raises ValueError naming target_length."""
    common.setup('numpy', 'manual', 'float32')
    raises_naming(lambda: model_of(target_length = bad), 'target_length')


@pytest.mark.parametrize('make', [layer_of, model_of], ids = ['EncoderDecoder', 'Transformer'])
def test_ac08_num_heads_that_does_not_divide_the_embedding_size_gives_both_numbers(make):
    """AC-08 / section 9: num_heads = 3 with embedding_dim = 16 raises ValueError whose message names num_heads and has both numbers (3, 16)."""
    common.setup('numpy', 'manual', 'float32')
    raises_naming(lambda: make(num_heads = 3, embedding_dim = 16), 'num_heads', 3, 16)


@pytest.mark.parametrize('make', [layer_of, model_of], ids = ['EncoderDecoder', 'Transformer'])
@pytest.mark.parametrize('name, bad', [('positional', 'rotary'), ('positional', 'nope'), ('positional', None), ('positional', 3),
                                       ('normalization', 'batch'), ('normalization', None), ('normalization', 1),
                                       ('units', 0), ('units', -4), ('units', 1.5), ('units', True), ('units', '8'),
                                       ('activation', 'no_such_activation'), ('activation', 3), ('activation', None),
                                       ('dropout', 1.0), ('dropout', -0.1), ('dropout', 2), ('dropout', 'x'), ('dropout', True), ('dropout', None)],
                         ids = lambda v: repr(v))
def test_ac08_positional_normalization_units_activation_and_dropout_are_checked_by_the_constructor(make, name, bad):
    """AC-08 / section 9: positional other than 'learned' / 'sinusoidal' (so 'rotary' is not offered), normalization other than 'layer' / 'rms',
    and units, activation and dropout that TransformerBlock refuses, raise ValueError naming the argument, from the constructor (no layer is
    built yet)."""
    common.setup('numpy', 'manual', 'float32')
    raises_naming(lambda: make(**{name: bad}), name)


def test_ac08_every_valid_option_is_accepted():
    """AC-08 (control of the checks above): positional 'learned' and 'sinusoidal', normalization 'layer' and 'rms', units None and 6, dropout
    0 and 0.5, activation 'relu' build."""
    common.setup('numpy', 'manual', 'float32')
    for positional in ('learned', 'sinusoidal'):
        for normalization in ('layer', 'rms'):
            layer_of(positional = positional, normalization = normalization)
            model_of(positional = positional, normalization = normalization)
    layer_of(units = 6, dropout = 0.5, activation = 'relu')
    model_of(units = 6, dropout = 0.5, activation = 'relu')


# ------------------------------------------------------------------ the shape of the build and of the forward pass

@pytest.mark.parametrize('shape', [(4,), (3,), (1,), (9, 2), (4, 3, 2), (7, 7)], ids = lambda s: str(s))
def test_ac08_encoder_decoder_built_on_a_bad_shape_gives_source_length_and_the_shape(shape):
    """AC-08 / section 9: EncoderDecoder(source_length = 4) built on a shape that is not (L,) with L > 4 ((4,), (3,), (1,), (9, 2), (4, 3, 2),
    (7, 7)) raises ValueError whose message has the number 4 and the shape as str(shape)."""
    common.setup('numpy', 'manual', 'float32')
    layer = layer_of(source_length = 4)
    raises_naming(lambda: layer.build(shape), 4, str(shape))


def test_ac08_encoder_decoder_built_on_a_good_shape_has_the_target_length_of_the_difference():
    """AC-08 (control): built on (5,), (9,) the layer's output_shape is (1, D) and (5, D)."""
    common.setup('numpy', 'manual', 'float32')
    for length, t in ((5, 1), (9, 5)):
        layer = layer_of(source_length = 4)
        layer.build((length,))
        assert tuple(layer.output_shape) == (t, 8)


@pytest.mark.parametrize('length', [0, 1, 4])
def test_ac08_forward_with_too_few_tokens_per_row_gives_both_numbers(length):
    """AC-08 / section 9: a layer built for source_length 4 and target length 3 refuses rows of fewer than 5 tokens (0, 1 or 4: no
    decoder input) with a ValueError whose message has the number received and the bound (4 or 5)."""
    common.setup('numpy', 'manual', 'float32')
    layer = layer_of()
    layer.build((7,))
    x = common.ints(np.zeros((2, length), dtype = np.int64))
    with pytest.raises(ValueError) as info:
        layer.forward(x, False)
    message = str(info.value)
    assert str(length) in message and ('5' in message or '4' in message), message


@pytest.mark.parametrize('length', [8, 9, 20])
def test_ac08_forward_with_too_many_tokens_per_row_gives_both_numbers(length):
    """AC-08 / section 9: rows of more than 7 tokens (S + T = 7) raise ValueError whose message has the number received and 7."""
    common.setup('numpy', 'manual', 'float32')
    layer = layer_of()
    layer.build((7,))
    x = common.ints(np.zeros((2, length), dtype = np.int64))
    raises_naming(lambda: layer.forward(x, False), length, 7)


def test_ac08_forward_of_the_model_with_too_many_tokens_is_refused_too():
    """AC-08: the model's forward refuses rows longer than source_length + target_length (ValueError naming the two numbers) and rows with
    no decoder input (ValueError), and takes the lengths from 5 to 7."""
    common.setup('numpy', 'manual', 'float32')
    model = model_of()
    with pytest.raises(ValueError):
        model.forward(common.ints(np.zeros((2, 8), dtype = np.int64)), False)
    with pytest.raises(ValueError):
        model.forward(common.ints(np.zeros((2, 4), dtype = np.int64)), False)
    for length in (5, 6, 7):
        assert tuple(model.forward(common.ints(np.zeros((2, length), dtype = np.int64)), False).shape) == (2, length - 4, 6)


# ------------------------------------------------------------------ translate

SOURCE_OK = np.array([[1, 2, 3, 4], [0, 6, 5, 1]], dtype = np.int64)
TRANSLATE_CASES = [
    # (argument named, label, call arguments as a dict of overrides of translate(source, start_token, ...))
    ('source', 'floats',           dict(source = SOURCE_OK.astype(np.float64))),
    ('source', 'float-values',     dict(source = np.array([[0.5, 1.0, 2.0, 3.0]]))),
    ('source', 'strings',          dict(source = [['a', 'b', 'c', 'd']])),
    ('source', 'bools',            dict(source = np.array([[True, False, True, False]]))),
    ('source', 'rank-0',           dict(source = np.int64(3))),
    ('source', 'rank-3',           dict(source = SOURCE_OK.reshape(1, 2, 4))),
    ('source', 'too-short',        dict(source = SOURCE_OK[:, :3])),
    ('source', 'too-long',         dict(source = np.zeros((2, 5), dtype = np.int64))),
    ('source', '1-D-too-short',    dict(source = SOURCE_OK[0, :2])),
    ('source', 'negative',         dict(source = np.array([[0, 1, -1, 2]]))),
    ('source', 'at-vocab',         dict(source = np.array([[0, 1, 7, 2]]))),
    ('source', 'above-vocab',      dict(source = np.array([[0, 1, 70, 2]]))),
    ('start_token', 'negative',    dict(start_token = -1)),
    ('start_token', 'at-vocab',    dict(start_token = 6)),
    ('start_token', 'float',       dict(start_token = 1.5)),
    ('start_token', 'whole-float', dict(start_token = 2.0)),
    ('start_token', 'bool',        dict(start_token = True)),
    ('start_token', 'str',         dict(start_token = '1')),
    ('start_token', 'none',        dict(start_token = None)),
    ('max_new_tokens', 'negative', dict(max_new_tokens = -1)),
    ('max_new_tokens', 'above-T',  dict(max_new_tokens = 4)),
    ('max_new_tokens', 'float',    dict(max_new_tokens = 1.5)),
    ('max_new_tokens', 'bool',     dict(max_new_tokens = True)),
    ('max_new_tokens', 'str',      dict(max_new_tokens = '2')),
    ('temperature', 'negative',    dict(temperature = -0.1)),
    ('temperature', 'nan',         dict(temperature = float('nan'))),
    ('temperature', 'inf',         dict(temperature = float('inf'))),
    ('temperature', 'bool',        dict(temperature = True)),
    ('temperature', 'str',         dict(temperature = 'hot')),
    ('temperature', 'none',        dict(temperature = None)),
    ('top_k', 'zero',              dict(top_k = 0)),
    ('top_k', 'negative',          dict(top_k = -2)),
    ('top_k', 'float',             dict(top_k = 1.5)),
    ('top_k', 'bool',              dict(top_k = True)),
    ('top_k', 'str',               dict(top_k = '2')),
]


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('argument, label, override', TRANSLATE_CASES, ids = ['{}-{}'.format(a, l) for a, l, _ in TRANSLATE_CASES])
def test_ac08_translate_refuses_a_bad_argument_naming_it_before_running_the_model_or_drawing(backend_name, argument, label, override):
    """AC-08 / section 9: each bad value of source (not an integer array, not 1-D or 2-D, last axis not source_length, values outside
    [0, source_vocab)), start_token (not an integer in [0, target_vocab)), max_new_tokens (not None or an integer in [0, target_length]),
    temperature (not a finite real number >= 0) and top_k (not None or an integer >= 1) raises ValueError naming the argument; encode and
    decode are not called and the backend generator is not advanced (the next draw after B.seed(n) is the first one)."""
    B = common.setup(backend_name, 'manual', 'float32')
    model = model_of()
    call = dict(source = SOURCE_OK, start_token = 1, max_new_tokens = None, temperature = 0.0, top_k = None)
    call.update(override)
    if isinstance(call['source'], np.ndarray) and call['source'].dtype.kind in 'iu' and backend_name == 'torch' and 'source' not in override:
        call['source'] = common.ints(call['source'])
    first = model.layers[0]
    enc_log, dec_log = [], []
    undo = [common.spy_instance(first, 'encode', enc_log), common.spy_instance(first, 'decode', dec_log)]
    try:
        B.seed(5)
        expected = common.to_np(B.uniform(0.0, 1.0, (3,)))
        B.seed(5)
        raises_naming(lambda: model.translate(call['source'], call['start_token'], call['max_new_tokens'], call['temperature'], call['top_k']), argument)
        assert not enc_log and not dec_log, 'the model was run before the check'
        assert np.array_equal(common.to_np(B.uniform(0.0, 1.0, (3,))), expected), 'a number was drawn before the check'
    finally:
        for restore in undo:
            restore()


@pytest.mark.parametrize('override', [dict(), dict(max_new_tokens = 3), dict(max_new_tokens = 0), dict(temperature = 1.0, top_k = 2), dict(top_k = 100),
                                      dict(temperature = 0)], ids = ['defaults', 'T', 'zero', 'sampled', 'big-top-k', 'int-zero-temperature'])
def test_ac08_the_translate_arguments_of_the_error_cases_are_valid_when_not_broken(override):
    """AC-08 (control): the base arguments of the error cases above, with these valid variations (max_new_tokens 0 and target_length, an
    integer temperature 0, top_k above the vocabulary), translate without error."""
    common.setup('numpy', 'manual', 'float32')
    model = model_of()
    call = dict(max_new_tokens = None, temperature = 0.0, top_k = None)
    call.update(override)
    out = model.translate(SOURCE_OK, 1, call['max_new_tokens'], call['temperature'], call['top_k'])
    assert out.shape[0] == 2


# ------------------------------------------------------------------ seq2seq_pairs

PAIR_CASES = [
    ('source', '1-D',           dict(source = [1, 2, 3])),
    ('source', '3-D',           dict(source = np.zeros((2, 3, 1), dtype = np.int64))),
    ('source', 'floats',        dict(source = np.array([[1.5, 2.0], [3.0, 4.0]]))),
    ('source', 'whole-floats',  dict(source = np.array([[1.0, 2.0], [3.0, 4.0]]))),
    ('source', 'strings',       dict(source = [['a', 'b'], ['c', 'd']])),
    ('target', '1-D',           dict(target = [1, 2])),
    ('target', '3-D',           dict(target = np.zeros((2, 2, 1), dtype = np.int64))),
    ('target', 'floats',        dict(target = np.array([[1.5], [2.0]]))),
    ('target', 'no-column',     dict(target = np.zeros((2, 0), dtype = np.int64))),
    ('start_token', 'negative', dict(start_token = -1)),
    ('start_token', 'float',    dict(start_token = 1.5)),
    ('start_token', 'bool',     dict(start_token = True)),
    ('start_token', 'str',      dict(start_token = '9')),
    ('start_token', 'none',     dict(start_token = None)),
]


@pytest.mark.parametrize('argument, label, override', PAIR_CASES, ids = ['{}-{}'.format(a, l) for a, l, _ in PAIR_CASES])
def test_ac08_seq2seq_pairs_refuses_a_bad_argument_naming_it(argument, label, override):
    """AC-08 / section 9: source and target that are not 2-D integer arrays (1-D, 3-D, floats, strings), a target with no column and a
    start_token that is not an integer of at least 0 (negative, float, bool, string, None) raise ValueError naming the argument."""
    from ztlearn.utils import seq2seq_pairs
    call = dict(source = [[1, 2], [3, 4]], target = [[5], [6]], start_token = 9)
    call.update(override)
    raises_naming(lambda: seq2seq_pairs(call['source'], call['target'], call['start_token']), argument)


def test_ac08_seq2seq_pairs_with_different_numbers_of_rows_names_both_arrays_and_the_counts():
    """AC-08 / section 9: source with 3 rows and target with 2 rows raise ValueError whose message names source and target and has both
    numbers of rows (3, 2)."""
    from ztlearn.utils import seq2seq_pairs
    raises_naming(lambda: seq2seq_pairs([[1], [2], [3]], [[4], [5]], 0), 'source', 'target', 3, 2)


def test_ac08_seq2seq_pairs_accepts_the_edge_values():
    """AC-08 (control): start_token 0 and a large one, T = 1 and a target of one row, are not errors."""
    from ztlearn.utils import seq2seq_pairs
    assert seq2seq_pairs([[1]], [[2]], 0)[0].tolist() == [[1, 0]]
    assert seq2seq_pairs([[1, 2]], [[3, 4, 5]], 10 ** 6)[0].tolist() == [[1, 2, 10 ** 6, 3, 4]]
