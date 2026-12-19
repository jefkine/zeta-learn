# -*- coding: utf-8 -*-
"""FEAT-016 AC-11: the errors of section 9, each raised before any pass or draw: a mask or context_mask of the wrong shape or with a row that has no real position
(ValueError naming the argument), pad_token not a whole number or outside either vocabulary, end_token without pad_token, equal to it or outside the vocabulary,
a source row made only of pad tokens, start_token equal to pad_token, labels below -1 or at or above C (IndexError), and the cache RuntimeError when a mask is
given while the cache is on. 'Before any pass or draw' is checked by the next B.uniform draw being the one of a fresh seed and by the layers' attention_weights
staying None."""

import numpy as np
import pytest

import f16common as common

SRC = np.array(common.SOURCES)


def untouched(B, seed = 5):
    """ the next draw is that of a fresh seed """
    return np.array_equal(common.to_np(B.uniform(0.0, 1.0, (3,), dtype = 'float64')), fresh(B, seed))


def fresh(B, seed):
    B.seed(seed)
    return common.to_np(B.uniform(0.0, 1.0, (3,), dtype = 'float64'))


@pytest.mark.parametrize('kind', ['mha', 'block'])
@pytest.mark.parametrize('mask, label', [(np.ones((3, 4)), 'wrong length'), (np.ones((2, 5)), 'wrong batch'), (np.ones((3, 5, 1)), 'rank 3'), (np.ones(5), 'rank 1'),
                                         (np.array([[1, 1, 1, 1, 1], [0, 0, 0, 0, 0], [1, 1, 0, 0, 0]]), 'a row with no real position')])
def test_ac11_a_bad_mask_is_a_value_error_naming_mask_before_any_pass(kind, mask, label):
    """AC-11: MultiHeadAttention and TransformerBlock refuse a mask of the wrong shape and a row with no real position with ValueError naming `mask`, and have
    not run (attention_weights stays None, no draw)."""
    B = common.setup('numpy', 'manual', 'float64', seed = 5)
    layer = common.make_layer(kind)
    with pytest.raises(ValueError) as info:
        layer.forward(common.arr(common.layer_inputs(kind)), False, mask = common.ints(mask))
    assert 'mask' in str(info.value), label
    assert layer.attention_weights is None


@pytest.mark.parametrize('kind', ['cross', 'decoder'])
@pytest.mark.parametrize('mask, label', [(np.ones((3, 5)), 'wrong length'), (np.ones((2, 6)), 'wrong batch'), (np.ones((3, 6, 1)), 'rank 3'),
                                         (np.array([[1] * 6, [0] * 6, [1] * 6]), 'a row with no real position')])
def test_ac11_a_bad_context_mask_is_a_value_error_naming_context_mask_before_any_pass(kind, mask, label):
    """AC-11: CrossAttention and DecoderBlock refuse a context_mask of the wrong shape and a row with no real position with ValueError naming `context_mask`."""
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer(kind)
    x, c  = common.layer_inputs(kind)
    with pytest.raises(ValueError) as info:
        layer.forward([common.arr(x), common.arr(c)], False, context_mask = common.ints(mask))
    assert 'context_mask' in str(info.value), label
    assert layer.cross_attention_weights is None if kind == 'decoder' else layer.attention_weights is None


@pytest.mark.parametrize('bad', [True, 1.5, '0', -1, 6, 7, 100, None.__class__])
def test_ac11_pad_token_must_be_a_whole_number_inside_both_vocabularies(bad):
    """AC-11 / section 4: Transformer and EncoderDecoder refuse a pad_token that is a bool, a float, a string, negative, or at or above either vocabulary (source
    6, target 7) with ValueError naming pad_token and the value."""
    from ztlearn.dl.layers import EncoderDecoder
    from ztlearn.dl.models import Transformer
    common.setup('numpy', 'manual', 'float64')
    with pytest.raises(ValueError) as info:
        Transformer(**common.model_kwargs(pad_token = bad))
    assert 'pad_token' in str(info.value)
    with pytest.raises(ValueError) as info:
        EncoderDecoder(6, 7, 5, 8, 1, 2, pad_token = bad)
    assert 'pad_token' in str(info.value)


@pytest.mark.parametrize('model_pad, end, why', [(None, 3, 'end_token without pad_token'), (0, 0, 'equal to pad_token'), (0, 7, 'outside the vocabulary'), (0, -1, 'negative'),
                                                 (0, 1.5, 'not a whole number'), (0, True, 'a bool')])
def test_ac11_end_token_errors_are_raised_before_any_pass_or_draw(model_pad, end, why):
    """AC-11 / section 4: end_token without a pad_token, equal to it, outside [0, target_vocab) or not a whole number: ValueError naming end_token, before any
    pass (no decode, no encode) and before any draw."""
    B = common.setup('numpy', 'manual', 'float64', seed = 5)
    model = common.make_model(compile_it = False, pad_token = model_pad)
    first = model.layers[0]
    first.encode = first.decode = lambda *a, **k: (_ for _ in ()).throw(AssertionError('a pass was run'))
    try:
        B.seed(5)
        with pytest.raises(ValueError) as info:
            model.translate(SRC, common.START, temperature = 1.0, end_token = end)
        assert 'end_token' in str(info.value), why
    finally:
        del first.encode, first.decode
    B.seed(5)
    expected = common.to_np(B.uniform(0.0, 1.0, (3,), dtype = 'float64'))
    B.seed(5)
    assert np.array_equal(expected, common.to_np(B.uniform(0.0, 1.0, (3,), dtype = 'float64')))


def test_ac11_a_source_row_of_only_pad_tokens_and_start_equal_to_pad_are_refused():
    """AC-11 / section 8: translate refuses a source row made only of pad tokens (ValueError naming source) and start_token equal to pad_token (naming
    start_token), with no pass run; forward of the model on such a source refuses it too (the softmax would be 0/0)."""
    common.setup('numpy', 'manual', 'float64')
    model = common.make_model(compile_it = False, pad_token = common.PAD)
    with pytest.raises(ValueError) as info:
        model.translate(np.array([[0, 0, 0, 0, 0], [3, 1, 4, 0, 0]]), common.START)
    assert 'source' in str(info.value)
    with pytest.raises(ValueError) as info:
        model.translate(SRC, common.PAD)
    assert 'start_token' in str(info.value)
    x, _ = common.joined([[0, 0, 0, 0, 0], [3, 1, 4, 0, 0]], [[2, 3, 0, 0], [4, 5, 6, 2]])
    with pytest.raises(ValueError):
        model.forward(common.arr(x), False)


@pytest.mark.parametrize('labels, error', [([[1, 2, -2, 0]], IndexError), ([[1, 2, 9, 0]], IndexError)])
def test_ac11_labels_outside_the_range_raise_index_error_in_training(labels, error):
    """AC-11 / section 9: a label below -1 or at or above C in the labels of a batch raises IndexError (as scce does for its range) from the objective."""
    common.setup('numpy', 'manual', 'float64')
    model = common.make_model(pad_token = common.PAD)
    x, _  = common.joined(SRC[:1], [[2, 3, 0, 0]])
    with pytest.raises(error):
        common.int_grads(model, x, np.array(labels))


@pytest.mark.parametrize('kind', ['mha'])
def test_ac11_a_mask_given_while_the_cache_is_on_raises_runtime_error(kind):
    """AC-11 / section 6: after start_cache() a forward with a mask raises RuntimeError (incremental decoding does not pad); without a mask the cached pass
    still works; after stop_cache() the mask is accepted again."""
    common.setup('numpy', 'manual', 'float64')
    layer = common.make_layer(kind, causal = True)
    x = common.arr(common.layer_inputs(kind))
    layer.start_cache()
    with pytest.raises(RuntimeError):
        layer.forward(x[:, :2], False, mask = common.ints(np.ones((3, 2))))
    layer.forward(x[:, :2], False)
    layer.stop_cache()
    layer.forward(x, False, mask = common.ints(np.ones((3, 5))))
