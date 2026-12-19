# -*- coding: utf-8 -*-
"""FEAT-016 AC-08: seq2seq_pairs(source, target, start_token, pad_token = None). With a pad token the labels are -1 exactly where the target is the pad token, the
inputs are as without it (source ++ [start] ++ target[:, :T - 1]), both results are copies (int64, no shared memory); right padding only (a real token after a
pad token is a ValueError naming target), start_token == pad_token is a ValueError, and the earlier errors still hold; without a pad token the labels are the
target as before."""

import numpy as np
import pytest

import f16common as common

SRC = np.array([[3, 1, 4], [2, 5, 0]])
TGT = np.array([[2, 3, 0, 0], [4, 5, 6, 0]])


def pairs(*a, **kw):
    from ztlearn.utils import seq2seq_pairs
    return seq2seq_pairs(*a, **kw)


def test_ac08_labels_are_minus_one_exactly_at_pad_positions_and_inputs_are_as_before():
    """AC-08: labels = target with -1 where target == pad_token; inputs = source ++ [start] ++ target[:, :-1] (the target itself, pad tokens included)."""
    inputs, labels = pairs(SRC, TGT, 7, pad_token = 0)
    assert labels.tolist() == [[2, 3, -1, -1], [4, 5, 6, -1]]
    assert inputs.tolist() == [[3, 1, 4, 7, 2, 3, 0], [2, 5, 0, 7, 4, 5, 6]]
    plain_inputs, plain_labels = pairs(SRC, TGT, 7)
    assert np.array_equal(plain_inputs, inputs) and np.array_equal(plain_labels, TGT)


def test_ac08_results_are_int64_copies():
    """AC-08: both arrays are numpy int64 and share no memory with the arguments, and changing them does not change the arguments."""
    src, tgt = SRC.copy(), TGT.copy()
    inputs, labels = pairs(src, tgt, 7, pad_token = 0)
    assert inputs.dtype == np.int64 and labels.dtype == np.int64
    assert not np.shares_memory(inputs, src) and not np.shares_memory(labels, tgt)
    labels[...] = 9
    inputs[...] = 9
    assert np.array_equal(tgt, TGT) and np.array_equal(src, SRC)


def test_ac08_a_row_of_only_pad_tokens_gives_labels_of_only_minus_one():
    """AC-08: a target row that is all pad tokens is accepted (right padding holds) and its labels are all -1."""
    _, labels = pairs(SRC, np.array([[2, 0, 0, 0], [0, 0, 0, 0]]), 7, pad_token = 0)
    assert labels.tolist() == [[2, -1, -1, -1], [-1, -1, -1, -1]]


@pytest.mark.parametrize('target', [[[2, 0, 3, 0], [4, 5, 6, 1]], [[0, 3, 0, 0], [4, 5, 6, 1]], [[2, 3, 0, 1], [4, 5, 6, 1]]])
def test_ac08_a_real_token_after_a_pad_token_is_refused(target):
    """AC-08 / FR-05: a target row with a real token after a pad token raises ValueError that names target (and the value at fault)."""
    with pytest.raises(ValueError) as info:
        pairs(SRC, np.array(target), 7, pad_token = 0)
    assert 'target' in str(info.value)


def test_ac08_the_other_errors():
    """AC-08 / sections 8, 9: start_token equal to pad_token, a pad_token that is not a whole number (a bool, a float, a string, -1) and every earlier error
    (rows of source and target differ, 1-D arrays, a negative start token) raise ValueError, before anything is returned."""
    with pytest.raises(ValueError) as info:
        pairs(SRC, TGT, 0, pad_token = 0)
    assert 'start_token' in str(info.value) or 'pad_token' in str(info.value)
    for bad in (True, 1.5, 'x', -1):
        with pytest.raises(ValueError) as info:
            pairs(SRC, TGT, 7, pad_token = bad)
        assert 'pad_token' in str(info.value), bad
    with pytest.raises(ValueError):
        pairs(SRC[:1], TGT, 7, pad_token = 0)
    with pytest.raises(ValueError):
        pairs(SRC[0], TGT, 7, pad_token = 0)
    with pytest.raises(ValueError):
        pairs(SRC, TGT, -1, pad_token = 0)


def test_ac08_without_a_pad_token_a_zero_in_the_target_is_a_real_label():
    """AC-08 (control): with pad_token None the target 0 stays the label 0 and a real token after a 0 raises no error."""
    _, labels = pairs(SRC, np.array([[2, 0, 3, 0], [4, 5, 6, 1]]), 7)
    assert labels.tolist() == [[2, 0, 3, 0], [4, 5, 6, 1]]
