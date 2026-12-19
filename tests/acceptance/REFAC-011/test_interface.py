# -*- coding: utf-8 -*-
"""REFAC-011 AC-04 and AC-05: GPT.greedy and GPT.sample keep their names, arguments and results; sample_kept exists in choice.py and sample_token is
sample_kept with the count of top_k_count; replacing top_k_count in gpt.py (and in choice.py) changes what generate (and translate) keeps."""

import inspect

import numpy as np
import pytest

import r11common as common


def tied_logits(rows = 4, vocab = 7, seed = 3):
    """ integer-valued float64 logits, so that ties are frequent (several largest, several at the k-th place) """
    return np.random.RandomState(seed).randint(-2, 3, (rows, vocab)).astype(np.float64)


def make_gpt(vocab = 7):
    from ztlearn.dl.models import GPT
    return GPT(vocab_size = vocab, max_length = 2, embedding_dim = 2, num_layers = 1, num_heads = 1)


def test_ac04_greedy_is_a_static_method_of_one_argument_and_sample_has_the_arguments_of_6b19be5():
    """AC-04: GPT.greedy is a staticmethod with the one argument logits; GPT.sample has the arguments (self, logits, temperature, top_k)."""
    from ztlearn.dl.models import GPT
    assert isinstance(inspect.getattr_static(GPT, 'greedy'), staticmethod)
    assert list(inspect.signature(GPT.greedy).parameters) == ['logits']
    assert list(inspect.signature(GPT.sample).parameters) == ['self', 'logits', 'temperature', 'top_k']


def test_ac04_greedy_returns_what_greedy_token_returns_on_logits_with_ties():
    """AC-04: on random logits with ties GPT.greedy equals choice.greedy_token (the first largest on a tie) and the numpy argmax."""
    from ztlearn import backend as B
    from ztlearn.dl.models import GPT
    from ztlearn.dl.models.choice import greedy_token
    common.setup('numpy')
    for seed in range(5):
        logits = B.asarray(tied_logits(seed = seed), dtype = 'float64')
        got    = B.to_numpy(GPT.greedy(logits))
        assert np.array_equal(got, B.to_numpy(greedy_token(logits)))
        assert np.array_equal(got, np.argmax(tied_logits(seed = seed), axis = 1))


@pytest.mark.parametrize('top_k', [None, 1, 3, 7, 50])
@pytest.mark.parametrize('temperature', [0.3, 1.0, 4.0])
def test_ac04_sample_returns_what_sample_token_returns_after_the_same_seed(temperature, top_k):
    """AC-04: on random logits with ties, GPT.sample(logits, t, k) and choice.sample_token(logits, t, k, vocab) give equal arrays after the same
    B.seed, and leave the generator in the same state; both equal the tokens stored by 6b19be5 semantics: the draw is one uniform per row."""
    from ztlearn import backend as B
    from ztlearn.dl.models.choice import sample_token
    common.setup('numpy')
    model = make_gpt()
    for seed in range(4):
        logits = B.asarray(tied_logits(seed = seed), dtype = 'float64')
        B.seed(9)
        got   = B.to_numpy(model.sample(logits, temperature, top_k))
        after = common.next_draw(B)
        B.seed(9)
        want       = B.to_numpy(sample_token(logits, temperature, top_k, 7))
        after_want = common.next_draw(B)
        assert np.array_equal(got, want) and after == after_want


def test_ac05_sample_kept_exists_with_the_arguments_of_the_spec():
    """AC-05: choice.py defines sample_kept(logits, temperature, count), alongside greedy_token and sample_token."""
    from ztlearn.dl.models import choice
    assert list(inspect.signature(choice.sample_kept).parameters) == ['logits', 'temperature', 'count']
    assert list(inspect.signature(choice.sample_token).parameters) == ['logits', 'temperature', 'top_k', 'vocab_size']
    assert list(inspect.signature(choice.greedy_token).parameters) == ['logits']


@pytest.mark.parametrize('top_k', [None, 1, 2, 5, 7, 50])
def test_ac05_sample_token_equals_sample_kept_with_the_count_of_top_k_count(top_k):
    """AC-05 / section 5: sample_token(l, t, k, v) and sample_kept(l, t, top_k_count(k is not None, k or 0, v)) give equal arrays after the same seed,
    with the same generator state afterwards."""
    from ztlearn import backend as B
    from ztlearn.dl.models import choice
    from ztlearn.dl.models.decisions import top_k_count
    common.setup('numpy')
    logits = B.asarray(tied_logits(rows = 5), dtype = 'float64')
    count  = top_k_count(top_k is not None, top_k if top_k is not None else 0, 7)
    B.seed(4)
    a = B.to_numpy(choice.sample_token(logits, 0.8, top_k, 7))
    da = common.next_draw(B)
    B.seed(4)
    b = B.to_numpy(choice.sample_kept(logits, 0.8, count))
    assert np.array_equal(a, b) and da == common.next_draw(B)


def test_ac05_sample_kept_keeps_the_count_largest_logits_and_more_on_a_tie():
    """AC-05: with count 2 on the row [5, 5, 5, 0] the three tied largest are kept (the draw never picks index 3); with count 1 on [1, 3, 3, 0]
    every draw is index 1 or 2 and never 0 or 3; with count 4 on the same row index 3 is drawn at least once in 200 draws."""
    from ztlearn import backend as B
    from ztlearn.dl.models import choice
    common.setup('numpy')
    row = lambda v: B.asarray(np.array([v], dtype = np.float64), dtype = 'float64')
    B.seed(1)
    assert {int(B.to_numpy(choice.sample_kept(row([5, 5, 5, 0]), 1.0, 2))[0]) for _ in range(100)} <= {0, 1, 2}
    assert {int(B.to_numpy(choice.sample_kept(row([1, 3, 3, 0]), 1.0, 1))[0]) for _ in range(100)} <= {1, 2}
    assert 3 in {int(B.to_numpy(choice.sample_kept(row([1, 3, 3, 0]), 5.0, 4))[0]) for _ in range(200)}


def test_ac05_replacing_top_k_count_in_gpt_py_changes_what_generate_keeps(monkeypatch):
    """AC-05: with ztlearn.dl.models.gpt.top_k_count replaced by a function that returns 1, sampled generation (top_k None, temperature 1) equals the
    greedy generation; with the real function it differs for at least one of 40 seeds (the sampling is real); the replaced function is called."""
    from ztlearn import backend as B
    from ztlearn.dl.models import GPT, gpt
    common.setup('numpy')
    model = GPT(**dict(common.GPT_SIZES))
    common.seed_weights(model, scale = 0.3)
    prompt = common.prompts(3)
    greedy = model.generate(prompt, 4, temperature = 0)
    differs = False
    for seed in range(40):
        B.seed(seed)
        differs = differs or not np.array_equal(model.generate(prompt, 4, temperature = 1.0), greedy)
    assert differs
    calls = []
    monkeypatch.setattr(gpt, 'top_k_count', lambda has_top_k, top_k, vocab_size: calls.append((has_top_k, top_k, vocab_size)) or 1)
    for seed in range(10):
        B.seed(seed)
        assert np.array_equal(model.generate(prompt, 4, temperature = 1.0), greedy)
    assert calls and all(c == (False, 0, 7) for c in calls)


def test_ac05_replacing_top_k_count_in_choice_py_changes_what_translate_keeps(monkeypatch):
    """AC-05: with ztlearn.dl.models.choice.top_k_count replaced by a function that returns 1, sampled translate equals the greedy translate."""
    from ztlearn import backend as B
    from ztlearn.dl.models import Transformer, choice
    common.setup('numpy')
    model = Transformer(**dict(common.TRANSLATE_SIZES))
    common.seed_weights(model, scale = 0.3)
    source = np.random.RandomState(5).randint(0, 6, (3, 4))
    greedy = model.translate(source, 2)
    monkeypatch.setattr(choice, 'top_k_count', lambda has_top_k, top_k, vocab_size: 1)
    for seed in range(10):
        B.seed(seed)
        assert np.array_equal(model.translate(source, 2, temperature = 1.0), greedy)
