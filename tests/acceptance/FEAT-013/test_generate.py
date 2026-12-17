# -*- coding: utf-8 -*-
"""FEAT-013 AC-06 and AC-07: generate with the cache. AC-06: with use_cache = True and False generate returns identical arrays in float64 for the
cases of spec section 8 (greedy; sampling with the same seed, with and without top_k; prompts shorter than, equal to and longer than max_length;
runs that cross max_length; 1-D and 2-D prompts; every positional value; experts; tie_weights; dropout in the model), on both backends and in
both modes, and the backend generator is in the same state afterwards (the next draws are equal). AC-07: the cache is used: the inputs that
generate gives to the model's forward are observed by wrapping model.forward (an instance attribute; the current generate calls
self.forward once per step). The expected shapes follow spec section 4: the prompt once, then one token per step while the whole sequence fits
in max_length, from the first step that does not fit the sliding window of the last max_length tokens, as without the cache. The names of the
private attributes that hold the cache are not looked at."""

import importlib

import numpy as np
import pytest

import f13common as common

ML = common.GEN['max_length']
V  = common.GEN['vocab_size']


def prompt_rows(n, t, seed = 3):
    return common.tokens_np(n, t, V, seed).tolist()


def generate_both(model, B, prompt, new, **kwargs):
    """ (without the cache, with it, draws after the first, draws after the second): the generator is seeded the same before each call """
    B.seed(17)
    plain = model.generate(prompt, new, use_cache = False, **kwargs)
    after_plain = common.count_draws(B)
    B.seed(17)
    cached = model.generate(prompt, new, use_cache = True, **kwargs)
    after_cached = common.count_draws(B)
    return plain, cached, after_plain, after_cached


# ------------------------------------------------------------------ AC-06

@pytest.mark.parametrize('case', common.GPT_IDS)
@pytest.mark.parametrize('config', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac06_greedy_generation_is_the_same_with_and_without_the_cache(config, case):
    """AC-06: for every GPT configuration, on both backends and in both modes (float64), generate(..., temperature = 0, use_cache = True)
    returns the identical array as with use_cache = False for prompts of 1, 3, max_length and more than max_length tokens, each with 0, 1, 5
    and 9 new tokens (9 crosses max_length in the middle for the short prompts), 2-D (3 rows) and 1-D; the result has the shape of the
    request, and no layer is in the mode afterwards."""
    backend_name, mode = config
    B = common.setup(backend_name, mode, 'float64')
    model = common.make_gpt(case, seed = 5)
    assert common.expected_cache_layers(case) == len(common.cache_layers(model))
    for t0 in (1, 3, ML, ML + 2):
        rows = prompt_rows(3, t0, seed = t0)
        for new in (0, 1, 5, 9):
            plain, cached, _, _ = generate_both(model, B, rows, new, temperature = 0)
            assert cached.shape == (3, t0 + new) and cached.dtype == np.int64
            assert np.array_equal(plain, cached), (case, t0, new)
            one_plain, one_cached, _, _ = generate_both(model, B, rows[0], new, temperature = 0)
            assert one_cached.shape == (t0 + new,) and np.array_equal(one_plain, one_cached), (case, t0, new)
            assert common.all_off(model)


@pytest.mark.parametrize('top_k', [None, 3], ids = ['all', 'top3'])
@pytest.mark.parametrize('case', common.GPT_IDS)
@pytest.mark.parametrize('config', common.CONFIGS, ids = common.CONFIG_IDS)
def test_ac06_sampling_is_the_same_with_the_same_seed_and_leaves_the_generator_in_the_same_state(config, case, top_k):
    """AC-06: with temperature 1.0 and 0.7, top_k None and 3, the same seed before each call, the sampled tokens with the cache equal those
    without it (prompts of 2, max_length and max_length + 2 tokens, 8 new tokens, 2-D and 1-D) and the backend generator is in the same
    state afterwards: the next four draws are equal (one draw per step in both paths)."""
    backend_name, mode = config
    B = common.setup(backend_name, mode, 'float64')
    model = common.make_gpt(case, seed = 6)
    for t0 in (2, ML, ML + 2):
        rows = prompt_rows(2, t0, seed = 30 + t0)
        for temperature in (1.0, 0.7):
            plain, cached, a, b = generate_both(model, B, rows, 8, temperature = temperature, top_k = top_k)
            assert np.array_equal(plain, cached), (case, t0, temperature)
            assert a == b, 'the generator is not in the same state afterwards'
            plain, cached, a, b = generate_both(model, B, rows[1], 8, temperature = temperature, top_k = top_k)
            assert np.array_equal(plain, cached) and a == b


@pytest.mark.parametrize('case', common.GPT_IDS)
@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_the_generated_tokens_vary_so_that_the_comparison_is_not_trivial(backend_name, case):
    """AC-06 (control): on the generation model with the weights of the greedy tests (seed 5) the greedy run over 3 x 8 new tokens has at
    least two different tokens, and with the weights of the sampling tests (seed 6) sampling at temperature 1.0 gives at least three: the
    equalities above are between non-trivial arrays."""
    B = common.setup(backend_name, 'manual', 'float64')
    greedy = common.make_gpt(case, seed = 5).generate(prompt_rows(3, 3), 8, temperature = 0, use_cache = True)[:, 3:]
    B.seed(3)
    sampled = common.make_gpt(case, seed = 6).generate(prompt_rows(3, 3), 8, temperature = 1.0, use_cache = True)[:, 3:]
    assert len(np.unique(greedy)) >= 2
    assert len(np.unique(sampled)) >= 3


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('case', ['learned', 'rotary'])
def test_ac06_a_prompt_of_exactly_max_length_feeds_the_prompt_with_the_cache_then_slides(backend_name, case):
    """AC-06 / section 8: a prompt of exactly max_length with 1, 2 and 4 new tokens (the first step still fits, the second does not): the
    arrays equal those without the cache."""
    B = common.setup(backend_name, 'manual', 'float64')
    model = common.make_gpt(case, seed = 5)
    rows = prompt_rows(2, ML, seed = 8)
    for new in (1, 2, 4):
        plain, cached, _, _ = generate_both(model, B, rows, new, temperature = 0)
        assert np.array_equal(plain, cached), new


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('case', ['learned', 'sinusoidal_rms', 'rotary'])
def test_ac06_logits_of_every_step_agree_within_1e_10(backend_name, case):
    """AC-06 / section 3: the logits that generate with the cache reads at each step agree with those without it within 1e-10 (float64):
    here the logits of the last position of the input of each step are recorded by wrapping forward in both runs (prompt of 2 tokens, 4
    new tokens: all steps fit)."""
    B = common.setup(backend_name, 'manual', 'float64')
    model = common.make_gpt(case, seed = 5)
    last = {}
    for use in (False, True):
        original = model.forward
        record = last.setdefault(use, [])

        def spy(inputs, training = False, original = original, record = record):
            out = original(inputs, training)
            record.append(common.to_np(out)[:, -1, :])
            return out

        model.forward = spy
        model.generate(prompt_rows(2, 2), 4, temperature = 0, use_cache = use)
        common.restore(model)
    assert len(last[False]) == len(last[True]) == 4
    for a, b in zip(last[False], last[True]):
        common.assert_close(b, a, 1e-10, 'step logits')


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac06_float32_runs_and_the_logits_agree_within_1e_4(backend_name):
    """AC-06 / section 3: in float32 generate with the cache returns a numpy int64 array of the requested shape that starts with the prompt
    and holds tokens in [0, vocab_size); the logits read at each step agree within 1e-4 with those of the run without the cache for every
    step up to the first one where a token differs (a token can differ only where two candidates are closer than that; the steps before
    it have the same input in both runs)."""
    common.setup(backend_name, 'manual', 'float32')
    model = common.make_gpt('rotary', seed = 5)
    rows = prompt_rows(2, 3)
    records, outs = {}, {}
    for use in (False, True):
        original = model.forward
        record = records.setdefault(use, [])

        def spy(inputs, training = False, original = original, record = record):
            res = original(inputs, training)
            record.append(common.to_np(res)[:, -1, :])
            return res

        model.forward = spy
        outs[use] = model.generate(rows, 6, temperature = 0, use_cache = use)
        common.restore(model)
    out = outs[True]
    assert out.dtype == np.int64 and out.shape == (2, 9) and np.array_equal(out[:, :3], np.array(rows)) and out.min() >= 0 and out.max() < V
    differ = np.nonzero(np.any(outs[False] != outs[True], axis = 0))[0]
    steps = 6 if len(differ) == 0 else int(differ[0]) - 3 + 1
    assert steps >= 1 and len(records[False]) == len(records[True]) == 6
    for a, b in zip(records[False][:steps], records[True][:steps]):
        common.assert_close(b, a, 1e-4, 'step logits')


# ------------------------------------------------------------------ AC-07: the cache is used

def expected_inputs(t0, new, window = ML):
    """ the shapes (columns) of the inputs of forward, step by step, with the cache: the prompt, then one token while the whole sequence fits,
    then the window (spec section 4) """
    if t0 > window:
        return [window] * new
    shapes = []
    for i in range(new):
        length = t0 + i
        shapes.append(t0 if i == 0 else 1 if length <= window else window)
    return shapes


def uncached_inputs(t0, new, window = ML):
    return [min(t0 + i, window) for i in range(new)]


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('t0, new', [(3, 7), (1, 4), (2, ML + 3), (ML, 4), (ML, 1), (ML + 2, 3), (5, 2)])
def test_ac07_forward_gets_the_prompt_once_then_one_token_per_step_then_the_window(backend_name, t0, new):
    """AC-07: with use_cache = True the model's forward is called once per step; the first input is the whole prompt, each later input is the
    newest token alone while the sequence (prompt plus the tokens so far) fits in max_length, and from the first step at which it no longer
    fits it is the last max_length tokens, as without the cache; a prompt longer than max_length is windowed from the first step. The values
    are checked too: the one-token inputs are the tokens generate has just chosen."""
    common.setup(backend_name, 'manual', 'float64')
    model = common.make_gpt('learned', seed = 5)
    rows = prompt_rows(2, t0)
    calls = common.spy_forward(model)
    out = model.generate(rows, new, temperature = 0, use_cache = True)
    common.restore(model)
    assert [c['shape'] for c in calls] == [(2, w) for w in expected_inputs(t0, new)]
    assert all(c['training'] is False for c in calls)
    for i, c in enumerate(calls):
        length = t0 + i
        cols = c['shape'][1]
        assert np.array_equal(c['values'], out[:, length - cols:length]), i
    assert np.array_equal(out[:, :t0], np.array(rows))


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('t0, new', [(3, 7), (ML, 3), (ML + 2, 3)])
def test_ac07_without_the_cache_the_inputs_are_those_of_before(backend_name, t0, new):
    """AC-07: with use_cache = False (and with the argument left out) forward gets the last min(length, max_length) tokens at each step,
    as before the task, and no layer is ever in the mode."""
    common.setup(backend_name, 'manual', 'float64')
    model = common.make_gpt('learned', seed = 5)
    rows = prompt_rows(2, t0)
    n_layers = common.expected_cache_layers('learned')
    for kwargs in ({}, {'use_cache': False}):
        calls = common.spy_forward(model)
        out = model.generate(rows, new, temperature = 0, **kwargs)
        common.restore(model)
        assert [c['shape'] for c in calls] == [(2, w) for w in uncached_inputs(t0, new)]
        assert all(c['lengths'] == [None] * n_layers for c in calls)
        for i, c in enumerate(calls):
            length = t0 + i
            assert np.array_equal(c['values'], out[:, max(length - ML, 0):length])


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('case', ['learned', 'rotary'])
def test_ac07_the_layers_are_in_the_mode_while_the_sequence_fits_and_out_of_it_from_the_first_slide(backend_name, case):
    """AC-07 / section 4 (steps 2 to 5): read before each call, the layers that have the mode report 0 positions at the prompt, then the
    number of positions fed so far (3, 4, 5 for a prompt of 3 and max_length 6) while the sequence fits; at the first step whose sequence no
    longer fits every layer has been stopped (cached_length None) and stays out; after generate none is in the mode."""
    common.setup(backend_name, 'manual', 'float64')
    model = common.make_gpt(case, seed = 5)
    n_layers = common.expected_cache_layers(case)
    calls = common.spy_forward(model)
    model.generate(prompt_rows(2, 3), 7, temperature = 0, use_cache = True)
    common.restore(model)
    seen = [c['lengths'] for c in calls]
    # steps: lengths 3, 4, 5, 6 fit (calls 0 to 3), lengths 7, 8, 9 do not (calls 4 to 6)
    assert seen[:4] == [[0] * n_layers, [3] * n_layers, [4] * n_layers, [5] * n_layers], seen
    assert seen[4:] == [[None] * n_layers] * 3, seen
    assert common.all_off(model)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac07_a_prompt_longer_than_max_length_never_starts_the_mode(backend_name):
    """AC-07 / section 4 step 1: for a prompt longer than max_length no layer is in the mode during any step."""
    common.setup(backend_name, 'manual', 'float64')
    model = common.make_gpt('learned', seed = 5)
    calls = common.spy_forward(model)
    model.generate(prompt_rows(2, ML + 3), 4, temperature = 0, use_cache = True)
    common.restore(model)
    assert len(calls) == 4 and all(c['lengths'] == [None] * len(c['lengths']) and c['lengths'] for c in calls)


def patch_context_start(monkeypatch, fake):
    """ replace context_start in the decisions module and, whatever the way gpt.py imports it, under every name gpt.py holds it """
    module   = importlib.import_module('ztlearn.dl.models.decisions')
    original = module.context_start
    monkeypatch.setattr(module, 'context_start', fake)
    gpt = importlib.import_module('ztlearn.dl.models.gpt')
    for key, value in list(vars(gpt).items()):
        if value is original:
            monkeypatch.setattr(gpt, key, fake)


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac07_whether_the_sequence_fits_is_decided_by_context_start(backend_name, monkeypatch):
    """AC-07 / section 4 step 3: with context_start replaced by a function that behaves as if the window were 4 tokens (max(length - 4, 0))
    the cached run feeds the prompt of 3, one token at length 4, and then windows of 4 tokens, and returns the same tokens as the run
    without the cache under the same replacement: the decision to leave the cache is context_start's (the model's max_length is 6)."""
    common.setup(backend_name, 'manual', 'float64')
    model = common.make_gpt('learned', seed = 5)
    patch_context_start(monkeypatch, lambda length, max_length: max(length - 4, 0))
    rows = prompt_rows(2, 3)
    calls = common.spy_forward(model)
    cached = model.generate(rows, 5, temperature = 0, use_cache = True)
    common.restore(model)
    assert [c['shape'][1] for c in calls] == [3, 1, 4, 4, 4], [c['shape'] for c in calls]
    assert common.all_off(model)
    plain = model.generate(rows, 5, temperature = 0, use_cache = False)
    assert np.array_equal(cached, plain)


# ------------------------------------------------------------------ AC-08 (clean state) lives in test_clean_state.py
