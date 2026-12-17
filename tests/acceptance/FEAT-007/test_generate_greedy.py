# -*- coding: utf-8 -*-
"""FEAT-007 AC-05: greedy generation (temperature = 0) against the reference loop of section 4, written in plain Python over
model.forward in f7common.ref_generate_greedy (crop to the last max_length tokens, forward with training = False, last position, first
index of the largest logit)."""

import numpy as np
import pytest

import f7common as common

V, ML = common.GEN['vocab_size'], common.GEN['max_length']


def prompt_rows(n, t, seed = 3):
    return common.tokens_np(n, t, V, seed).tolist()


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('new_tokens', [0, 1, 4, ML + 3], ids = ['n0', 'n1', 'n4', 'n_more_than_max_length'])
@pytest.mark.parametrize('prompt_length', [1, 3, ML, ML + 2], ids = ['t1', 't3', 't_max_length', 't_longer_than_max_length'])
def test_ac05_greedy_generation_equals_the_reference_loop(backend_name, new_tokens, prompt_length):
    """AC-05: for max_new_tokens of 0, 1, 4 and more than max_length and prompts of 1, 3, max_length and more than max_length tokens (1-D and 2-D), generate(..., temperature = 0) equals the reference loop (window of the last max_length tokens) token for token, on each backend."""
    common.setup(backend_name, 'manual', 'float64')
    model = common.gen_model()
    rows = prompt_rows(3, prompt_length)
    got2 = model.generate(rows, new_tokens, temperature = 0)
    want2 = common.ref_generate_greedy(model, rows, new_tokens, ML)
    assert got2.shape == (3, prompt_length + new_tokens)
    assert np.array_equal(got2, want2)
    got1 = model.generate(rows[0], new_tokens, temperature = 0)
    assert got1.shape == (prompt_length + new_tokens,)
    assert np.array_equal(got1, common.ref_generate_greedy(model, rows[0], new_tokens, ML))


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('kind', common.PROMPT_KINDS)
def test_ac05_the_result_is_a_numpy_int64_array_that_starts_with_the_prompt(backend_name, kind):
    """AC-05 / section 3: for a prompt given as a list, a numpy array or a backend array, 1-D or 2-D, the result is a numpy.ndarray of dtype int64 (on both backends), of the same rank as the prompt with T0 + max_new_tokens columns, and its first T0 columns are the prompt."""
    common.setup(backend_name, 'manual', 'float64')
    model = common.gen_model()
    rows = prompt_rows(2, 4)
    for prompt_rows_, rank in ((rows, 2), (rows[0], 1)):
        out = model.generate(common.as_prompt(kind, prompt_rows_), 5, temperature = 0)
        assert type(out) is np.ndarray and out.dtype == np.int64 and out.ndim == rank
        assert out.shape == (2, 9) if rank == 2 else out.shape == (9,)
        assert np.array_equal(out[..., :4], np.array(prompt_rows_, dtype = np.int64))
        assert np.array_equal(out, common.ref_generate_greedy(model, prompt_rows_, 5, ML))


def test_ac05_section_5_rows_about_generate():
    """AC-05 / section 5: generate([1, 2, 3], 5, temperature = 0) has shape (8,) and starts with 1, 2, 3; generate([[1, 2], [3, 4]], 0) is the prompt as an int64 array of shape (2, 2); the default temperature is 1.0 (the signature of generate begins with (tokens, max_new_tokens, temperature = 1.0, top_k = None); arguments added after top_k by a later task (FEAT-013 adds use_cache) are tolerated: the first four names are compared)."""
    import inspect
    common.setup('numpy', 'manual', 'float64')
    model = common.gen_model()
    out = model.generate([1, 2, 3], 5, temperature = 0)
    assert out.shape == (8,) and out.tolist()[:3] == [1, 2, 3]
    same = model.generate([[1, 2], [3, 4]], 0)
    assert same.dtype == np.int64 and same.shape == (2, 2) and same.tolist() == [[1, 2], [3, 4]]
    sig = inspect.signature(model.generate)
    assert list(sig.parameters)[:4] == ['tokens', 'max_new_tokens', 'temperature', 'top_k']
    assert sig.parameters['temperature'].default == 1.0 and sig.parameters['top_k'].default is None
    assert sig.parameters['tokens'].default is inspect.Parameter.empty and sig.parameters['max_new_tokens'].default is inspect.Parameter.empty


def test_ac05_a_prompt_of_max_length_with_four_new_tokens_reads_the_last_max_length_tokens_each_step():
    """AC-05 / section 5: a prompt of length max_length with 4 new tokens works, and the model's forward is called 4 times, each time with training false and the last max_length tokens (width max_length), the first call with the prompt itself; for a shorter prompt the width grows by one each step until max_length."""
    common.setup('numpy', 'manual', 'float64')
    model = common.gen_model()
    calls = []
    original = model.forward

    def spy(inputs, training = False):
        calls.append((np.array(common.to_np(inputs)), training))
        return original(inputs, training)

    model.forward = spy
    rows = prompt_rows(2, ML)
    out = model.generate(rows, 4, temperature = 0)
    assert len(calls) == 4 and not any(t for _, t in calls)
    assert [c.shape for c, _ in calls] == [(2, ML)] * 4
    assert np.array_equal(calls[0][0], np.array(rows))
    for j in range(1, 4):
        assert np.array_equal(calls[j][0], out[:, j:ML + j])
    calls.clear()
    short = prompt_rows(2, 3)
    model.generate(short, ML + 1, temperature = 0)
    assert [c.shape[1] for c, _ in calls] == [min(3 + i, ML) for i in range(ML + 1)]


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac05_rows_of_a_2d_prompt_equal_their_1d_results(backend_name):
    """AC-05: with temperature = 0 a row's result does not depend on the other rows: each row of generate(2-D prompt) equals generate(that row as a 1-D prompt), including for a prompt longer than max_length."""
    common.setup(backend_name, 'manual', 'float64')
    model = common.gen_model()
    for t in (2, ML + 3):
        rows = prompt_rows(4, t, seed = t)
        both = model.generate(rows, 7, temperature = 0)
        for i, r in enumerate(rows):
            assert np.array_equal(both[i], model.generate(r, 7, temperature = 0)), (t, i)


def test_ac05_greedy_is_identical_in_the_four_configurations_from_the_same_weights():
    """AC-05 / section 3: with the weights seeded by name, greedy generation (1-D and 2-D prompts, a window that slides) gives the same tokens in numpy manual, numpy auto, torch manual and torch auto."""
    common.need('torch')
    results = {}
    for backend_name, mode in common.CONFIGS:
        common.setup(backend_name, mode, 'float64')
        model = common.gen_model()
        rows  = prompt_rows(3, 4, seed = 8)
        results[(backend_name, mode)] = (model.generate(rows, ML + 4, temperature = 0), model.generate(rows[1], 9, temperature = 0))
        if (backend_name, mode) == common.CONFIGS[0]:
            assert np.array_equal(results[(backend_name, mode)][0], common.ref_generate_greedy(model, rows, ML + 4, ML))
    first = results[common.CONFIGS[0]]
    for key, value in results.items():
        assert np.array_equal(value[0], first[0]) and np.array_equal(value[1], first[1]), key


@pytest.mark.parametrize('positional', common.POSITIONALS)
@pytest.mark.parametrize('normalization', common.NORMALIZATIONS)
def test_ac05_greedy_equals_the_reference_for_both_positional_and_normalization_values(positional, normalization):
    """AC-05 / section 8: the reference loop is matched for positional 'learned' and 'sinusoidal' and normalization 'layer' and 'rms', with a window that slides."""
    common.setup('numpy', 'manual', 'float64')
    model = common.gen_model(positional = positional, normalization = normalization)
    rows = prompt_rows(2, 5, seed = 4)
    assert np.array_equal(model.generate(rows, ML + 2, temperature = 0), common.ref_generate_greedy(model, rows, ML + 2, ML))


def test_ac05_greedy_takes_the_first_index_on_a_tie():
    """AC-05 / section 4: when the largest logit is tied, temperature = 0 picks the first index: logits [1, 3, 3, 0, 2, 3, -1] always give token 1."""
    common.setup('numpy', 'manual', 'float64')
    model = common.fixed_logit_model([1.0, 3.0, 3.0, 0.0, 2.0, 3.0, -1.0])
    out = model.generate([[5, 6], [0, 0]], 4, temperature = 0)
    assert out[:, 2:].tolist() == [[1] * 4, [1] * 4]


def test_ac05_greedy_follows_the_largest_logit_of_a_fixed_model():
    """AC-05: on a model whose logits are fixed, greedy generation appends the index of the largest logit every step (logits with the maximum at index 4)."""
    common.setup('numpy', 'manual', 'float64')
    model = common.fixed_logit_model([0.5, -1.0, 2.0, 1.0, 2.5, 0.0, -3.0])
    assert model.generate([0], 3, temperature = 0).tolist() == [0, 4, 4, 4]


@pytest.mark.parametrize('temperature', [0, 0.0])
def test_ac05_temperature_zero_as_int_or_float_is_greedy_and_leaves_the_generator_untouched(temperature):
    """AC-05 / section 5: temperature 0 (int) and 0.0 are greedy, ignore top_k, and do not advance the backend generator: after B.seed(5) and a greedy generation, the next draw of B.uniform equals the first draw after B.seed(5)."""
    B = common.setup('numpy', 'manual', 'float64')
    model = common.gen_model()
    B.seed(5)
    want = common.to_np(B.uniform(0.0, 1.0, (4,)))
    B.seed(5)
    out = model.generate([[1, 2], [3, 4]], 5, temperature = temperature, top_k = 3)
    assert np.array_equal(out, common.ref_generate_greedy(model, [[1, 2], [3, 4]], 5, ML))
    assert np.array_equal(common.to_np(B.uniform(0.0, 1.0, (4,))), want)
