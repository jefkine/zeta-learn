# -*- coding: utf-8 -*-
"""FEAT-016 AC-09: Transformer.translate(..., end_token = e) on a model with pad_token. After the first e of a row every later token is the pad token; the tokens up
to and including the first e equal those of the single-row call; the result keeps the shape (N, max_new_tokens) (also 1-D input); the number of decode calls is
the longest unfinished length (no pass is run once every row has ended); without end_token the result is that of a model without masks; sampling draws one
number per row per step as before (the next draw after the call equals the one after as many steps of draws)."""

import numpy as np
import pytest

import f16common as common

SOURCES = np.array(common.SOURCES)


def model_and_end(max_new = 4):
    common.setup('numpy', 'manual', 'float64')
    model = common.make_model(compile_it = False, pad_token = common.PAD)
    plain = model.translate(SOURCES, common.START, max_new_tokens = max_new)
    return model, plain


def pick_end(plain):
    """ a token that some row writes at step 1 or 2 (not the pad token, not the last step), so that rows end at different steps """
    for step in (1, 2):
        for n in range(plain.shape[0]):
            if plain[n, step] != common.PAD:
                return int(plain[n, step])
    raise AssertionError('no usable end token in {}'.format(plain.tolist()))


def expected_row(plain_row, end):
    out, ended = [], False
    for token in plain_row.tolist():
        out.append(common.PAD if ended else token)
        ended = ended or token == end
    return out


def test_ac09_tokens_after_the_first_end_token_are_pad_and_the_prefix_is_that_of_the_single_row_call():
    """AC-09 / FR-06: per row the result equals the greedy tokens without end_token up to and including the first end token, then pad tokens; and a call on
    that row alone gives the same row; the shape is (N, max_new_tokens)."""
    model, plain = model_and_end()
    end  = pick_end(plain)
    got  = model.translate(SOURCES, common.START, max_new_tokens = 4, end_token = end)
    assert got.shape == (3, 4) and got.dtype == np.int64
    assert got.tolist() == [expected_row(plain[n], end) for n in range(3)]
    for n in range(3):
        assert model.translate(SOURCES[n:n + 1], common.START, max_new_tokens = 4, end_token = end)[0].tolist() == got[n].tolist()
    one = model.translate(SOURCES[0], common.START, max_new_tokens = 4, end_token = end)
    assert one.shape == (4,) and one.tolist() == got[0].tolist()


def test_ac09_the_number_of_decode_calls_is_the_longest_unfinished_length():
    """AC-09: decode of the first layer is called as many times as the longest row needs (the step of the last first-end-token + 1), and max_new_tokens times
    when some row never ends; encode is called once."""
    model, plain = model_and_end()
    end   = pick_end(plain)
    first = model.layers[0]
    calls = {'decode': 0, 'encode': 0}
    real_decode, real_encode = first.decode, first.encode

    def decode(*a, **k):
        calls['decode'] += 1
        return real_decode(*a, **k)

    def encode(*a, **k):
        calls['encode'] += 1
        return real_encode(*a, **k)

    first.decode, first.encode = decode, encode
    try:
        model.translate(SOURCES, common.START, max_new_tokens = 4, end_token = end)
        lengths = [(plain[n].tolist().index(end) + 1) if end in plain[n].tolist() else 4 for n in range(3)]
        assert calls['decode'] == max(lengths) and calls['encode'] == 1
        calls['decode'] = 0
        model.translate(SOURCES, common.START, max_new_tokens = 4)
        assert calls['decode'] == 4
    finally:
        del first.decode, first.encode


def test_ac09_without_end_token_the_result_is_that_of_a_model_without_masks():
    """AC-09: translate without end_token on a model with pad_token gives the tokens that the same weights give with pad_token = None when the sources have no
    padding (sampled calls included, from the same seed, with the same next draw)."""
    from ztlearn import backend as B
    common.setup('numpy', 'manual', 'float64')
    padded, plain = common.make_model(compile_it = False, pad_token = common.PAD), common.make_model(compile_it = False)
    src = np.array([[3, 1, 4, 2, 5], [2, 5, 1, 3, 4]])
    assert np.array_equal(padded.translate(src, 1), plain.translate(src, 1))
    B.seed(3)
    a = padded.translate(src, 1, temperature = 1.0, top_k = 3)
    da = common.to_np(B.uniform(0.0, 1.0, (4,), dtype = 'float64'))
    B.seed(3)
    b = plain.translate(src, 1, temperature = 1.0, top_k = 3)
    assert np.array_equal(a, b) and np.array_equal(da, common.to_np(B.uniform(0.0, 1.0, (4,), dtype = 'float64')))


def test_ac09_sampling_draws_one_number_per_row_per_step_until_every_row_has_ended():
    """AC-09 / FR-06: with temperature > 0 and an end token, the generator after the call is where it is after (steps run) draws of shape (N, 1), the number
    of steps being the number of decode calls; rows that have ended get the pad token whatever is drawn for them."""
    from ztlearn import backend as B
    model, plain = model_and_end()
    first = model.layers[0]
    steps = {'n': 0}
    real  = first.decode

    def decode(*a, **k):
        steps['n'] += 1
        return real(*a, **k)

    first.decode = decode
    try:
        for seed in range(6):
            steps['n'] = 0
            B.seed(seed)
            got = model.translate(SOURCES, common.START, max_new_tokens = 4, temperature = 1.0, end_token = 3)
            after = common.to_np(B.uniform(0.0, 1.0, (4,), dtype = 'float64'))
            B.seed(seed)
            for _ in range(steps['n']):
                B.uniform(0.0, 1.0, (3, 1), dtype = 'float64')
            assert np.array_equal(after, common.to_np(B.uniform(0.0, 1.0, (4,), dtype = 'float64'))), seed
            for row in got.tolist():
                if 3 in row:
                    assert all(t == common.PAD for t in row[row.index(3) + 1:]), row
    finally:
        del first.decode


def test_ac09_max_new_tokens_zero_and_a_first_token_that_is_the_end_token():
    """AC-09 / section 8: with max_new_tokens = 0 the result has shape (N, 0) and no pass is run; a row whose first token is the end token is that token
    followed by pad tokens."""
    model, plain = model_and_end()
    assert model.translate(SOURCES, common.START, max_new_tokens = 0, end_token = 3).shape == (3, 0)
    end = int(plain[0, 0])
    if end == common.PAD:
        pytest.fail('the first greedy token of row 0 is the pad token: the fixture weights need another seed')
    got = model.translate(SOURCES[:1], common.START, max_new_tokens = 4, end_token = end)
    assert got[0].tolist() == [end, common.PAD, common.PAD, common.PAD]
