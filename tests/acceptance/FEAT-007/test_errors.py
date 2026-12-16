# -*- coding: utf-8 -*-
"""FEAT-007 AC-11: every error case of section 9 for GPT and generate: ValueError whose message names the argument (or the offending
value), raised before any token is generated."""

import math

import numpy as np
import pytest

import f7common as common

V, ML = common.GEN['vocab_size'], common.GEN['max_length']

BAD_INTS = [0, -1, True, 2.5, '3', None]
INT_ARGS = ['vocab_size', 'max_length', 'embedding_dim', 'num_layers', 'num_heads']


def build(**overrides):
    args = dict(vocab_size = 10, max_length = 8, embedding_dim = 16, num_layers = 2, num_heads = 4)
    args.update(overrides)
    return common.gpt_class()(**args)


def raises_naming(name, **overrides):
    with pytest.raises(ValueError) as info:
        build(**overrides)
    assert name in str(info.value), (name, str(info.value))


@pytest.mark.parametrize('name', INT_ARGS)
@pytest.mark.parametrize('bad', BAD_INTS, ids = [repr(b) for b in BAD_INTS])
def test_ac11_gpt_sizes_must_be_integers_of_at_least_1(name, bad):
    """AC-11: vocab_size, max_length, embedding_dim, num_layers and num_heads each reject 0, -1, True, 2.5, '3' and None with a ValueError that names the argument."""
    common.setup('numpy', 'manual', 'float32')
    raises_naming(name, **{name: bad})


def test_ac11_heads_that_do_not_divide_the_width():
    """AC-11 / section 5: GPT(10, 8, 16, 2, 3) and GPT(10, 8, 16, 2, 32) raise ValueError, and the message mentions the heads."""
    common.setup('numpy', 'manual', 'float32')
    for heads in (3, 32):
        with pytest.raises(ValueError) as info:
            build(num_heads = heads)
        assert 'head' in str(info.value).lower(), str(info.value)


@pytest.mark.parametrize('bad', ['foo', 'Learned', '', None, 1, True])
def test_ac11_positional_must_be_learned_or_sinusoidal(bad):
    """AC-11: positional other than 'learned' or 'sinusoidal' (including None, a number, a bool and other spellings) raises ValueError naming positional."""
    common.setup('numpy', 'manual', 'float32')
    raises_naming('positional', positional = bad)


@pytest.mark.parametrize('bad', ['batch', 'Layer', '', None, 1])
def test_ac11_normalization_must_be_layer_or_rms(bad):
    """AC-11: normalization other than 'layer' or 'rms' raises ValueError naming normalization."""
    common.setup('numpy', 'manual', 'float32')
    raises_naming('normalization', normalization = bad)


@pytest.mark.parametrize('bad', [-0.1, 1.0, 1.5, True, '0.1', None, float('nan')], ids = ['neg', 'one', 'above', 'bool', 'str', 'none', 'nan'])
def test_ac11_dropout_must_be_a_real_number_from_0_up_to_but_excluding_1(bad):
    """AC-11 (dropout as in TransformerBlock): -0.1, 1.0, 1.5, True, '0.1', None and nan raise ValueError naming dropout."""
    common.setup('numpy', 'manual', 'float32')
    raises_naming('dropout', dropout = bad)


@pytest.mark.parametrize('bad', ['nope', None, 3, ''])
def test_ac11_activation_must_be_a_known_activation(bad):
    """AC-11 (activation as in TransformerBlock): an unknown name, None, a number and '' raise ValueError naming activation."""
    common.setup('numpy', 'manual', 'float32')
    raises_naming('activation', activation = bad)


@pytest.mark.parametrize('bad', [0, -2, True, 1.5, '8'])
def test_ac11_units_must_be_none_or_an_integer_of_at_least_1(bad):
    """AC-11 (units as in TransformerBlock): 0, -2, True, 1.5 and '8' raise ValueError naming units; None and 24 are accepted."""
    common.setup('numpy', 'manual', 'float32')
    raises_naming('units', units = bad)
    build(units = None)
    build(units = 24)


def test_ac11_numpy_integers_and_the_valid_edge_values_are_accepted():
    """AC-11 (control): numpy integers are integers (np.int64 sizes build), 1 is accepted for every size, dropout 0 and 0.99 are accepted."""
    common.setup('numpy', 'manual', 'float32')
    build(vocab_size = np.int64(10), max_length = np.int32(8), embedding_dim = np.int64(16), num_layers = np.int64(2), num_heads = np.int64(4))
    common.gpt_class()(1, 1, 1, 1, 1)
    build(dropout = 0)
    build(dropout = 0.99)


# ------------------------------------------------------------------ generate

class Guard:
    """ counts the forward passes and shows whether the backend generator moved """

    def __init__(self, B, model):
        self.calls = 0
        self.B     = B
        self.model = model
        self.original = model.forward
        outer = self

        def spy(inputs, training = False):
            outer.calls += 1
            return outer.original(inputs, training)

        model.forward = spy
        B.seed(5)
        self.first = common.to_np(B.uniform(0.0, 1.0, (3,)))
        B.seed(5)

    def check(self):
        assert self.calls == 0, 'a forward pass ran before the error'
        assert np.array_equal(common.to_np(self.B.uniform(0.0, 1.0, (3,))), self.first), 'the generator was used before the error'


def prompt_cases():
    return [('empty-list', []), ('empty-2d', [[]]), ('rank-3', [[[1, 2]]]), ('rank-0', 3), ('rank-0-array', np.array(3)),
            ('negative', [1, -1]), ('equal-to-vocab', [1, V]), ('huge', [10 ** 6]), ('negative-2d', [[0, 1], [-3, 2]]),
            ('too-large-2d', [[0, 1], [2, V + 4]]), ('fractional', [1.5, 2]), ('fractional-array', np.array([[0.5, 1.0]])),
            ('strings', ['a', 'b']), ('none', [None, 1]), ('nan', [float('nan'), 1.0])]


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('label, prompt', prompt_cases(), ids = [c[0] for c in prompt_cases()])
def test_ac11_a_bad_prompt_raises_value_error_before_any_token_is_generated(backend_name, label, prompt):
    """AC-11 / section 9: an empty prompt, a prompt of rank other than 1 or 2 (including a scalar), a token outside [0, vocab_size) (negative, equal to vocab_size, huge) and non-integer values (fractions, strings, None, nan) raise ValueError that mentions the tokens or the prompt, with no forward pass and no draw from the generator, on each backend."""
    B = common.setup(backend_name, 'manual', 'float64')
    model = common.gen_model()
    guard = Guard(B, model)
    with pytest.raises(ValueError) as info:
        model.generate(prompt, 3, temperature = 1.0)
    assert 'token' in str(info.value).lower() or 'prompt' in str(info.value).lower(), str(info.value)
    guard.check()


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac11_a_bad_prompt_is_rejected_for_greedy_and_for_zero_new_tokens_too(backend_name):
    """AC-11: the prompt is validated whatever the temperature and also for max_new_tokens = 0."""
    B = common.setup(backend_name, 'manual', 'float64')
    model = common.gen_model()
    for kwargs, n in (({'temperature': 0}, 3), ({}, 0), ({'top_k': 2}, 2)):
        with pytest.raises(ValueError):
            model.generate([1, V], n, **kwargs)
        with pytest.raises(ValueError):
            model.generate([], n, **kwargs)


BAD_NEW = [-1, True, 1.5, '2', None]
BAD_TEMPERATURE = [-0.1, -1, float('nan'), float('inf'), float('-inf'), True, '1', None]
BAD_TOP_K = [0, -1, True, 2.5, '3']


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('bad', BAD_NEW, ids = [repr(b) for b in BAD_NEW])
def test_ac11_max_new_tokens_must_be_an_integer_of_at_least_0(backend_name, bad):
    """AC-11: max_new_tokens of -1, True, 1.5, '2' and None raise ValueError naming max_new_tokens, before any forward pass or draw."""
    B = common.setup(backend_name, 'manual', 'float64')
    model = common.gen_model()
    guard = Guard(B, model)
    with pytest.raises(ValueError) as info:
        model.generate([1, 2], bad)
    assert 'max_new_tokens' in str(info.value), str(info.value)
    guard.check()


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('bad', BAD_TEMPERATURE, ids = [repr(b) for b in BAD_TEMPERATURE])
def test_ac11_temperature_must_be_a_finite_real_number_of_at_least_0(backend_name, bad):
    """AC-11: temperature of -0.1, -1, nan, inf, -inf, True, '1' and None raise ValueError naming temperature, before any forward pass or draw (also with max_new_tokens = 0)."""
    B = common.setup(backend_name, 'manual', 'float64')
    model = common.gen_model()
    guard = Guard(B, model)
    for n in (3, 0):
        with pytest.raises(ValueError) as info:
            model.generate([1, 2], n, temperature = bad)
        assert 'temperature' in str(info.value), str(info.value)
    guard.check()


@pytest.mark.parametrize('backend_name', common.BACKENDS)
@pytest.mark.parametrize('bad', BAD_TOP_K, ids = [repr(b) for b in BAD_TOP_K])
def test_ac11_top_k_must_be_none_or_an_integer_of_at_least_1(backend_name, bad):
    """AC-11: top_k of 0, -1, True, 2.5 and '3' raise ValueError naming top_k, before any forward pass or draw (with temperature 1 and with temperature 0)."""
    B = common.setup(backend_name, 'manual', 'float64')
    model = common.gen_model()
    guard = Guard(B, model)
    for temperature in (1.0, 0):
        with pytest.raises(ValueError) as info:
            model.generate([1, 2], 3, temperature = temperature, top_k = bad)
        assert 'top_k' in str(info.value), str(info.value)
    guard.check()


@pytest.mark.parametrize('backend_name', common.BACKENDS)
def test_ac11_valid_edge_arguments_are_accepted(backend_name):
    """AC-11 (control): numpy integers for max_new_tokens and top_k, integer and numpy float temperatures, top_k of 1 and of more than vocab_size, and max_new_tokens of 0 are accepted."""
    B = common.setup(backend_name, 'manual', 'float64')
    model = common.gen_model()
    assert model.generate([1, 2], np.int64(2), temperature = 0).shape == (4,)
    assert model.generate([1, 2], 2, temperature = np.float64(0.5), top_k = np.int64(3)).shape == (4,)
    assert model.generate([1, 2], 2, temperature = 2, top_k = 1).shape == (4,)
    assert model.generate([1, 2], 2, temperature = 1, top_k = 10 ** 6).shape == (4,)
    assert model.generate([1, 2], 0).tolist() == [1, 2]
