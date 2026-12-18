# -*- coding: utf-8 -*-
"""FEAT-015 AC-07: seq2seq_pairs. The arrays of section 4 for the cases of section 8 (numpy int64 whatever the input kind or backend, the inputs
of the caller unchanged); and the pair fed to a model gives labels aligned so that position t of the logits predicts target[:, t]."""

import numpy as np
import pytest

import f15common as common


def pairs():
    from ztlearn.utils import seq2seq_pairs
    return seq2seq_pairs


def test_ac07_the_example_of_section_5():
    """AC-07 / section 5: seq2seq_pairs([[1, 2, 3]], [[3, 2, 1]], 9) gives ([[1, 2, 3, 9, 3, 2]], [[3, 2, 1]]), both numpy int64."""
    inputs, labels = pairs()([[1, 2, 3]], [[3, 2, 1]], 9)
    assert type(inputs) is np.ndarray and type(labels) is np.ndarray and inputs.dtype == np.int64 and labels.dtype == np.int64
    assert inputs.tolist() == [[1, 2, 3, 9, 3, 2]] and labels.tolist() == [[3, 2, 1]]


@pytest.mark.parametrize('s, t', [(3, 3), (5, 2), (2, 6), (4, 1), (1, 1)])
def test_ac07_inputs_are_source_start_and_the_target_shifted_right_and_labels_are_the_target(s, t):
    """AC-07 / section 4: for S and T equal and different, T = 1 and S = 1: inputs[i] = source[i] ++ [start_token] ++ target[i, :T - 1] (shape
    (N, S + T)) and labels equal target (shape (N, T)); the values are written out by the loops of the test."""
    rng = np.random.RandomState(s * 10 + t)
    src = rng.randint(0, 9, (4, s))
    tgt = rng.randint(0, 9, (4, t))
    inputs, labels = pairs()(src, tgt, 7)
    assert inputs.shape == (4, s + t) and labels.shape == (4, t)
    for i in range(4):
        row = list(src[i]) + [7] + list(tgt[i, :t - 1])
        assert inputs[i].tolist() == row
        assert labels[i].tolist() == tgt[i].tolist()


def test_ac07_target_length_one_gives_the_source_and_the_start_token():
    """AC-07 / section 8: with T = 1 the inputs are the source followed by the start token, and the labels are the one-column target."""
    inputs, labels = pairs()([[4, 5], [6, 7]], [[1], [2]], 3)
    assert inputs.tolist() == [[4, 5, 3], [6, 7, 3]] and labels.tolist() == [[1], [2]]


@pytest.mark.parametrize('kind', ['list', 'numpy', 'numpy32', 'backend-numpy', 'backend-torch'])
def test_ac07_lists_numpy_and_backend_arrays_give_numpy_int64(kind):
    """AC-07 / section 4: source and target as lists, numpy arrays (int64 or int32) or backend arrays (numpy backend, torch backend) give the
    same numpy int64 arrays, whichever backend is active; the caller's arrays are not changed."""
    from ztlearn import backend as B
    if kind == 'backend-torch':
        common.setup('torch', 'manual', 'float32')
    else:
        common.setup('numpy', 'manual', 'float32')
    src = np.array([[1, 2, 3], [4, 5, 6]])
    tgt = np.array([[6, 5], [3, 2]])
    if kind == 'list':
        a, b = src.tolist(), tgt.tolist()
    elif kind == 'numpy':
        a, b = src.astype(np.int64), tgt.astype(np.int64)
    elif kind == 'numpy32':
        a, b = src.astype(np.int32), tgt.astype(np.int32)
    else:
        a, b = B.asarray(src, dtype = 'int64'), B.asarray(tgt, dtype = 'int64')
    inputs, labels = pairs()(a, b, 9)
    assert type(inputs) is np.ndarray and type(labels) is np.ndarray and inputs.dtype == np.int64 and labels.dtype == np.int64
    assert inputs.tolist() == [[1, 2, 3, 9, 6], [4, 5, 6, 9, 3]] and labels.tolist() == [[6, 5], [3, 2]]
    assert np.array_equal(common.to_np(a), src) and np.array_equal(common.to_np(b), tgt)


def test_ac07_the_result_does_not_share_memory_with_the_caller():
    """AC-07: changing the returned labels does not change the target array the caller passed (a copy, not a view)."""
    tgt = np.array([[1, 2, 3]])
    _, labels = pairs()(np.array([[0, 0]]), tgt, 5)
    labels[0, 0] = 99
    assert tgt.tolist() == [[1, 2, 3]]


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('case_id', ['equal_learned_layer', 'long_source_rms_sin', 'long_target_h1'])
def test_ac07_logits_at_position_t_see_the_target_before_t_and_are_labelled_with_target_t(backend_name, case_id):
    """AC-07 / section 4 (teacher forcing): with the arrays from seq2seq_pairs fed to a model (float64, each backend), the logits at position
    t do not change when target[:, t:] changes (the label of position t is not visible to it) and the logits at position t + 1 do change
    when target[:, t] changes (the decoder input there is target[:, t]); position 0 sees only the start token and the source. So position t
    of the logits predicts target[:, t]."""
    case = common.CASES[case_id]
    common.setup(backend_name, 'manual', 'float64')
    model = common.make_model(case, compile_it = False)
    src = np.random.RandomState(1).randint(0, case['sv'] - 1, (case['n'], case['s']))
    tgt = np.random.RandomState(2).randint(0, case['tv'] - 1, (case['n'], case['t']))
    start = case['tv'] - 1
    inputs, labels = pairs()(src, tgt, start)
    assert labels.tolist() == tgt.tolist()
    base = common.to_np(model.forward(common.ints(inputs), False))
    assert base.shape == (case['n'], case['t'], case['tv'])
    for t in range(case['t']):
        other = tgt.copy()
        other[:, t:] = (other[:, t:] + 1) % (case['tv'] - 1)
        inputs2, labels2 = pairs()(src, other, start)
        assert not np.array_equal(labels2, labels)
        got = common.to_np(model.forward(common.ints(inputs2), False))
        common.assert_close(got[:, :t + 1, :], base[:, :t + 1, :], 1e-10, 'positions up to {} after changing target[:, {}:]'.format(t, t))
        if t + 1 < case['t']:
            assert np.max(np.abs(got[:, t + 1, :] - base[:, t + 1, :])) > 1e-9, 'position {} does not see target[:, {}]'.format(t + 1, t)
