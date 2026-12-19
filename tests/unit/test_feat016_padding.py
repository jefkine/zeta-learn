import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.dl.layers import MultiHeadAttention, CrossAttention, EncoderDecoder
from ztlearn.dl.models import Transformer
from ztlearn.objectives import ObjectiveFunction
from ztlearn.utils import seq2seq_pairs


def attention(heads = 2, **kwargs):
    layer = MultiHeadAttention(heads, **kwargs)
    layer.name = 'attn'
    layer.build((4, 6))
    return layer


def test_masked_keys_get_weight_exactly_zero_and_rows_sum_to_one(numpy_only):
    B.seed(1)
    layer = attention()
    x     = B.asarray(np.random.RandomState(0).normal(size = (2, 4, 6)), dtype = 'float32')
    layer.forward(x, False, mask = np.array([[1, 1, 0, 0], [1, 1, 1, 1]]))
    weights = np.asarray(layer.attention_weights)
    assert np.all(weights[0, :, :, 2:] == 0.0)
    assert np.allclose(weights.sum(axis = -1), 1.0, atol = 1e-6)


def test_all_ones_mask_equals_no_mask(numpy_only):
    B.seed(1)
    layer = attention(causal = True)
    x     = B.asarray(np.random.RandomState(0).normal(size = (2, 4, 6)), dtype = 'float32')
    plain  = np.asarray(layer.forward(x, False))
    masked = np.asarray(layer.forward(x, False, mask = np.ones((2, 4))))
    assert np.array_equal(plain, masked)


def test_bad_masks_raise_value_error_naming_the_argument(numpy_only):
    layer = attention()
    x     = B.zeros((2, 4, 6))
    for bad in (np.ones((2, 3)), np.ones((3, 4)), np.ones(4), np.array([[1, 1, 1, 1], [0, 0, 0, 0]])):
        with pytest.raises(ValueError, match = 'mask'):
            layer.forward(x, False, mask = bad)

    cross = CrossAttention(2)
    cross.build([(4, 6), (5, 6)])
    with pytest.raises(ValueError, match = 'context_mask'):
        cross.forward([x, B.zeros((2, 5, 6))], False, context_mask = np.ones((2, 4)))


def test_mask_with_the_cache_on_is_a_runtime_error(numpy_only):
    layer = attention(causal = True)
    layer.start_cache()
    with pytest.raises(RuntimeError):
        layer.forward(B.zeros((2, 1, 6)), False, mask = np.ones((2, 1)))


def test_masked_loss_by_hand(numpy_only):
    logits = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 3.0]])
    labels = np.array([0, -1, 1])
    loss   = ObjectiveFunction('masked_scce').forward(B.asarray(logits), B.asarray(labels, dtype = 'int64'))
    expected = (np.log(2.0) + np.log(1.0 + np.exp(-2.0))) / 3
    assert float(loss) == pytest.approx(expected, abs = 1e-6)

    grad = ObjectiveFunction('masked_scce').backward(B.asarray(logits), B.asarray(labels, dtype = 'int64'))
    assert np.all(np.asarray(grad)[1] == 0.0)
    assert np.asarray(grad)[0].tolist() == pytest.approx([-0.5 / 3, 0.5 / 3], abs = 1e-6)


def test_all_labels_ignored_and_range_errors(numpy_only):
    objective = ObjectiveFunction('masked_scce')
    logits    = B.asarray(np.ones((3, 2)))
    assert float(objective.forward(logits, B.asarray([-1, -1, -1], dtype = 'int64'))) == 0.0
    assert float(objective.accuracy(logits, B.asarray([-1, -1, -1], dtype = 'int64'))) == 0.0
    with pytest.raises(IndexError):
        objective.forward(logits, B.asarray([0, -2, 1], dtype = 'int64'))
    with pytest.raises(IndexError):
        objective.forward(logits, B.asarray([0, 2, 1], dtype = 'int64'))


def test_seq2seq_pairs_with_a_pad_token():
    inputs, labels = seq2seq_pairs([[3, 1], [2, 5]], [[2, 3, 0], [4, 0, 0]], 7, pad_token = 0)
    assert labels.tolist() == [[2, 3, -1], [4, -1, -1]]
    assert inputs.tolist() == [[3, 1, 7, 2, 3], [2, 5, 7, 4, 0]]
    with pytest.raises(ValueError, match = 'target'):
        seq2seq_pairs([[3, 1]], [[2, 0, 3]], 7, pad_token = 0)
    with pytest.raises(ValueError, match = 'start_token'):
        seq2seq_pairs([[3, 1]], [[2, 0, 0]], 0, pad_token = 0)


def test_pad_token_is_checked(numpy_only):
    for bad in (True, 1.5, -1, 6):
        with pytest.raises(ValueError, match = 'pad_token'):
            EncoderDecoder(6, 7, 4, 8, 1, 2, pad_token = bad)


def test_translate_pads_after_the_end_token(numpy_only):
    B.seed(2)
    model  = Transformer(6, 7, 4, 5, 8, 1, 2, positional = 'sinusoidal', pad_token = 0)
    source = np.array([[3, 1, 4, 0], [2, 5, 1, 3]])
    plain  = model.translate(source, 1)
    end    = int(plain[0, 1])
    got    = model.translate(source, 1, end_token = end)
    assert got.shape == plain.shape
    for row, free in zip(got.tolist(), plain.tolist()):
        cut = free.index(end) + 1 if end in free else len(free)
        assert row == free[:cut] + [0] * (len(free) - cut)
    with pytest.raises(ValueError, match = 'end_token'):
        model.translate(source, 1, end_token = 0)
