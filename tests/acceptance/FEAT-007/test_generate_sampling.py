# -*- coding: utf-8 -*-
"""FEAT-007 AC-06: sampling. Candidates, seeding, top_k = 1 and temperature 0.01 against greedy, and the frequencies of many seeded draws on
a model whose logits are fixed (the final Dense weights are zero and its bias holds the wanted logits, so every position of every input
gives the same logits). Expected probabilities are those of the pseudo-code of section 4, computed in plain Python: softmax of the logits
that are >= the k-th largest, divided by the temperature."""

import random

import numpy as np
import pytest

import f7common as common

V, ML = common.GEN['vocab_size'], common.GEN['max_length']

LOGITS = [2.0, 1.0, 1.0, 0.0, -1.0, 0.5, -2.0]    # index 1 and 2 tie
DRAW_ROWS, DRAW_STEPS, DRAW_TOLERANCE = 1000, 8, 0.03    # 8,000 draws per setting

SETTINGS = [(1.0, None), (2.0, None), (0.5, None), (1.0, 3), (2.0, 3), (1.0, 2), (1.0, V), (1.0, V + 5), (2.0, 1), (1.0, 1)]
SETTING_IDS = ['t{}-k{}'.format(t, k) for t, k in SETTINGS]


def keep(k):
    return V if k is None else k


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('temperature', [0.01, 1.0, 2.0])
@pytest.mark.parametrize('top_k', [None, 1, 2, 3, V, V + 5])
def test_ac06_every_sampled_token_is_a_kept_candidate_of_its_step(backend_name, temperature, top_k):
    """AC-06 / section 8: for temperature 0.01, 1 and 2 and top_k None, 1, 2, 3, vocab_size and more than vocab_size, on each backend, every sampled token is one of the candidates kept at its step: its logit (computed by the test's own forward over the generated prefix) is >= the k-th largest logit of its row; the window slides (prompt 3, 9 new tokens, max_length 6)."""
    B = common.setup(backend_name, 'manual', 'float64')
    model = common.gen_model()
    rows = common.tokens_np(3, 3, V, seed = 5).tolist()
    B.seed(21)
    out = model.generate(rows, 9, temperature = temperature, top_k = top_k)
    assert out.shape == (3, 12) and out.dtype == np.int64 and out.min() >= 0 and out.max() < V
    for j in range(9):
        logits = common.last_logits(model, out[:, :3 + j].tolist(), ML)
        for i in range(3):
            assert int(out[i, 3 + j]) in common.kept_indices(logits[i], keep(top_k)), (i, j)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_the_same_seed_gives_the_same_tokens_and_another_seed_other_tokens(backend_name):
    """AC-06 / section 3: after B.seed(n) two sampled generations are identical (1-D and 2-D prompts, with and without top_k); another seed gives other tokens (a model with equal logits, 4 rows x 40 new tokens, differs)."""
    B = common.setup(backend_name, 'manual', 'float64')
    model = common.gen_model()
    for top_k in (None, 3):
        B.seed(77)
        a = model.generate([[1, 2], [3, 4]], 20, temperature = 1.0, top_k = top_k)
        B.seed(77)
        b = model.generate([[1, 2], [3, 4]], 20, temperature = 1.0, top_k = top_k)
        assert np.array_equal(a, b)
    B.seed(78)
    one = model.generate([1, 2, 3], 20, temperature = 1.0)
    B.seed(78)
    assert np.array_equal(one, model.generate([1, 2, 3], 20, temperature = 1.0))
    flat = common.fixed_logit_model([0.0] * V)
    B.seed(1)
    x = flat.generate([[0], [1], [2], [3]], 40, temperature = 1.0)
    B.seed(2)
    y = flat.generate([[0], [1], [2], [3]], 40, temperature = 1.0)
    assert not np.array_equal(x[:, 1:], y[:, 1:])


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('temperature', [0.5, 1.0, 2.0])
@pytest.mark.parametrize('prompt_length', [3, ML + 2])
def test_ac06_top_k_one_equals_greedy(backend_name, temperature, prompt_length):
    """AC-06 / section 5: with top_k = 1 and any temperature > 0, generation equals greedy generation when no row has tied largest logits (random weights): 1-D and 2-D prompts, a prompt that fits and one longer than max_length, on each backend."""
    B = common.setup(backend_name, 'manual', 'float64')
    model = common.gen_model()
    rows = common.tokens_np(3, prompt_length, V, seed = 6).tolist()
    greedy = model.generate(rows, 7, temperature = 0)
    B.seed(9)
    assert np.array_equal(model.generate(rows, 7, temperature = temperature, top_k = 1), greedy)
    B.seed(9)
    assert np.array_equal(model.generate(rows[0], 7, temperature = temperature, top_k = 1), greedy[0])


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_a_small_temperature_with_distinct_logits_equals_greedy(backend_name):
    """AC-06: with temperature 0.01 and distinct logits (every step along the greedy path has a gap of at least GAP_MIN between the two largest logits, checked by the test's own forward) sampling gives the greedy tokens, on each backend and for several seeds."""
    B = common.setup(backend_name, 'manual', 'float64')
    model = common.gen_model()
    rows = common.tokens_np(3, 3, V, seed = 5).tolist()
    greedy = model.generate(rows, 9, temperature = 0)
    for j in range(9):
        for row in common.last_logits(model, greedy[:, :3 + j].tolist(), ML):
            top = sorted(row, reverse = True)
            assert top[0] - top[1] >= common.GAP_MIN, 'the premise of the test (distinct logits) fails: {}'.format(top[:2])
    for seed in (1, 2, 3):
        B.seed(seed)
        assert np.array_equal(model.generate(rows, 9, temperature = 0.01), greedy)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('temperature, top_k', SETTINGS, ids = SETTING_IDS)
def test_ac06_frequencies_of_seeded_draws_match_the_softmax_probabilities(backend_name, temperature, top_k):
    """AC-06: on a model whose logits are fixed ([2, 1, 1, 0, -1, 0.5, -2]; the tie at index 1 and 2 matters for top_k = 2, which keeps three candidates), 8,000 seeded draws (1,000 prompts x 8 new tokens) on each backend have frequencies within 0.03 of softmax(kept logits / temperature) at temperature 0.5, 1 and 2, with top_k None, 1, 2, 3, vocab_size and more than vocab_size; a token with probability 0 is never drawn."""
    B = common.setup(backend_name, 'manual', 'float64')
    model = common.fixed_logit_model(LOGITS)
    want = common.softmax_kept(LOGITS, temperature, keep(top_k))
    assert abs(sum(want) - 1.0) < 1e-12
    prompts = common.tokens_np(DRAW_ROWS, 2, V, seed = 11)
    B.seed(2024)
    out = model.generate(prompts, DRAW_STEPS, temperature = temperature, top_k = top_k)
    assert out.shape == (DRAW_ROWS, 2 + DRAW_STEPS)
    drawn = out[:, 2:].reshape(-1)
    assert drawn.size == DRAW_ROWS * DRAW_STEPS
    freq = np.bincount(drawn, minlength = V) / float(drawn.size)
    for i in range(V):
        if want[i] == 0.0:
            assert freq[i] == 0.0, 'token {} has probability 0 but was drawn'.format(i)
        else:
            assert abs(freq[i] - want[i]) <= DRAW_TOLERANCE, (i, float(freq[i]), want[i])


def test_ac06_the_ties_at_the_k_th_logit_are_all_kept():
    """AC-06 / section 15: with logits [2, 1, 1, 0, ...] and top_k = 2 the candidates are the indices 0, 1 and 2 (a tie with the 2nd largest is kept): all three are drawn in 3,000 draws on numpy."""
    B = common.setup('numpy', 'manual', 'float64')
    model = common.fixed_logit_model(LOGITS)
    B.seed(5)
    out = model.generate(common.tokens_np(500, 1, V, seed = 2), 6, temperature = 1.0, top_k = 2)
    assert set(np.unique(out[:, 1:]).tolist()) == {0, 1, 2}


def test_ac06_numpy_global_random_state_is_not_touched_and_does_not_matter():
    """AC-06 / FR-05: on the numpy backend sampling leaves numpy.random's global state and Python's random state exactly as they were, and a different global seed gives the same tokens after the same B.seed."""
    B = common.setup('numpy', 'manual', 'float64')
    model = common.gen_model()
    saved = np.random.get_state()
    try:
        np.random.seed(12345)
        random.seed(99)
        before_np, before_py = np.random.get_state(), random.getstate()
        B.seed(4)
        a = model.generate([[1, 2], [3, 4]], 8, temperature = 1.0, top_k = 4)
        after_np = np.random.get_state()
        assert before_np[0] == after_np[0] and np.array_equal(before_np[1], after_np[1]) and before_np[2:] == after_np[2:]
        assert random.getstate() == before_py
        np.random.seed(777)
        B.seed(4)
        assert np.array_equal(model.generate([[1, 2], [3, 4]], 8, temperature = 1.0, top_k = 4), a)
    finally:
        np.random.set_state(saved)


def test_ac06_torch_global_random_state_is_not_touched():
    """AC-06 / FR-05: on the torch backend sampling leaves torch's global generator state and numpy's global state as they were."""
    import torch
    B = common.setup('torch', 'manual', 'float64')
    model = common.gen_model()
    torch_before = torch.get_rng_state().clone()
    np_before = np.random.get_state()
    B.seed(4)
    model.generate([[1, 2], [3, 4]], 8, temperature = 1.0, top_k = 4)
    assert torch.equal(torch.get_rng_state(), torch_before)
    after = np.random.get_state()
    assert np.array_equal(np_before[1], after[1]) and np_before[2:] == after[2:]


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_sampling_draws_from_the_backend_generator(backend_name):
    """AC-06 / FR-05: sampling advances the backend generator: after B.seed(6) and a sampled generation, the next B.uniform draw differs from the first draw after B.seed(6)."""
    B = common.setup(backend_name, 'manual', 'float64')
    model = common.gen_model()
    B.seed(6)
    first = common.to_np(B.uniform(0.0, 1.0, (3,)))
    B.seed(6)
    model.generate([[1, 2]], 5, temperature = 1.0)
    assert not np.array_equal(common.to_np(B.uniform(0.0, 1.0, (3,))), first)
