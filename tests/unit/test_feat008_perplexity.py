# -*- coding: utf-8 -*-

import math

import pytest

from ztlearn import backend as B
from ztlearn.utils import perplexity


def test_known_values():
    assert perplexity(0.0) == 1.0
    assert perplexity(math.log(4)) == pytest.approx(4.0, abs = 1e-12)
    assert perplexity(64 * math.log(10), 64) == pytest.approx(10.0, abs = 1e-9)


def test_list_and_tuple_give_a_list_and_the_input_is_unchanged():
    losses = [0.0, math.log(2)]
    assert perplexity(losses, 1) == pytest.approx([1.0, 2.0])
    assert losses == [0.0, math.log(2)]
    assert isinstance(perplexity((0.0, 1.0)), list)
    assert perplexity([]) == []


def test_integer_negative_and_overflowing_losses():
    assert perplexity(0) == 1.0
    assert perplexity(-1.0) < 1.0
    assert perplexity(1e6) == math.inf
    assert isinstance(perplexity(2), float)


def test_zero_dimensional_backend_array_counts_as_a_number():
    value = perplexity(B.asarray(math.log(3)))
    assert isinstance(value, float)
    assert value == pytest.approx(3.0)


@pytest.mark.parametrize('length', [0, -1, 1.0, 2.5, True, None, '3'])
def test_bad_length(length):
    with pytest.raises(ValueError, match = 'length'):
        perplexity(1.0, length)


@pytest.mark.parametrize('loss', [True, None, 'a', [[1.0]], 1j, {'a': 1}, float('nan'), [1.0, True], [1.0, float('nan')]])
def test_bad_loss(loss):
    with pytest.raises(ValueError, match = 'loss'):
        perplexity(loss)
