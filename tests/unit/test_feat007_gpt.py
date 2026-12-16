# -*- coding: utf-8 -*-

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.dl.models import GPT, Sequential
from ztlearn.dl.models import decisions
from ztlearn.dl.models import gpt as gpt_module
from ztlearn.dl.layers import Dropout, TransformerBlock, PositionalEncoding
from ztlearn.utils import CharTokenizer, next_token_pairs


def small(**kwargs):
    sizes = dict(vocab_size = 7, max_length = 6, embedding_dim = 8, num_layers = 2, num_heads = 2)
    sizes.update(kwargs)
    B.seed(3)
    return GPT(**sizes)


def test_decision_values_from_the_spec():
    assert [decisions.context_start(5, 8), decisions.context_start(8, 8), decisions.context_start(11, 8)] == [0, 0, 3]
    assert [decisions.top_k_count(False, 0, 10), decisions.top_k_count(True, 3, 10), decisions.top_k_count(True, 50, 10)] == [10, 3, 10]


def test_structure_and_logit_shape():
    model = small()
    assert isinstance(model, Sequential) and len(model.layers) == 6
    out = B.to_numpy(model.forward(np.array([[1, 2, 3]]), training = False))
    assert out.shape == (1, 3, 7)
    assert len(small(dropout = 0.1).layers) == 7 and isinstance(small(dropout = 0.1).layers[2], Dropout)
    assert isinstance(small(positional = 'sinusoidal').layers[1], PositionalEncoding)
    assert sum(isinstance(l, TransformerBlock) for l in small(num_layers = 3).layers) == 3


def test_compile_defaults_to_sparse_categorical_crossentropy():
    model = small()
    model.compile()
    assert model.loss == 'sparse_categorical_crossentropy'


@pytest.mark.parametrize('bad', [{'num_heads': 3}, {'vocab_size': 0}, {'positional': 'x'}, {'normalization': 'x'}, {'max_length': True}])
def test_constructor_rejects_bad_arguments(bad):
    with pytest.raises(ValueError):
        small(**bad)


def test_greedy_generation_matches_a_loop_over_forward():
    model = small()
    prompt = [1, 2, 3, 4, 5]
    got    = model.generate(prompt, 5, temperature = 0)
    rows   = list(prompt)
    for _ in range(5):
        start  = max(0, len(rows) - model.max_length)
        logits = B.to_numpy(model.forward(np.array([rows[start:]]), training = False))[0, -1]
        rows.append(int(np.argmax(logits)))
    assert got.dtype == np.int64 and got.shape == (10,) and got.tolist() == rows


def test_two_dimensional_prompt_and_zero_new_tokens():
    model = small()
    assert model.generate([[1, 2], [3, 4]], 0).tolist() == [[1, 2], [3, 4]]
    both = model.generate([[1, 2], [3, 4]], 3, temperature = 0)
    assert both[1].tolist() == model.generate([3, 4], 3, temperature = 0).tolist()


def test_top_k_one_equals_greedy_and_sampling_repeats_with_a_seed():
    model = small()
    greedy = model.generate([1, 2], 6, temperature = 0)
    B.seed(1)
    assert model.generate([1, 2], 6, temperature = 1.0, top_k = 1).tolist() == greedy.tolist()
    B.seed(9)
    first = model.generate([1, 2], 6, temperature = 1.0)
    B.seed(9)
    assert model.generate([1, 2], 6, temperature = 1.0).tolist() == first.tolist()


def test_generate_leaves_parameters_and_gradients_alone():
    model  = small()
    before = [B.to_numpy(p.value).copy() for p in model.parameters()]
    model.generate([1, 2, 3], 4, temperature = 1.0, top_k = 3)
    assert all(np.array_equal(b, B.to_numpy(p.value)) for b, p in zip(before, model.parameters()))
    assert all(p.grad is None for p in model.parameters())
    assert model.objective is None and model.optimizer is None


@pytest.mark.parametrize('call', [lambda m: m.generate([], 2), lambda m: m.generate([1, 7], 2), lambda m: m.generate([1], -1),
                                  lambda m: m.generate([1], 1, temperature = -1.0), lambda m: m.generate([1], 1, top_k = 0),
                                  lambda m: m.generate([1.5], 1)])
def test_generate_rejects_bad_arguments(call):
    with pytest.raises(ValueError):
        call(small())


def test_wiring_generate_uses_context_start(monkeypatch):
    model = small()
    seen  = []

    def one_token_window(length, max_length):
        seen.append((length, max_length))
        return length - 1

    monkeypatch.setattr(gpt_module, 'context_start', one_token_window)
    widths = []
    original = model.forward
    model.forward = lambda x, training = False: (widths.append(B.shape(B.asarray(x))[1]), original(x, training))[1]
    model.generate([1, 2, 3], 2, temperature = 0)
    assert seen == [(3, 6), (4, 6)] and widths == [1, 1]


def test_wiring_generate_uses_top_k_count(monkeypatch):
    model = small()
    monkeypatch.setattr(gpt_module, 'top_k_count', lambda has_top_k, top_k, vocab_size: 1)
    B.seed(2)
    got = model.generate([1, 2], 5, temperature = 1.0)
    assert got.tolist() == model.generate([1, 2], 5, temperature = 0).tolist()


def test_char_tokenizer():
    tok = CharTokenizer('hello')
    assert tok.chars == ['e', 'h', 'l', 'o'] and tok.vocab_size == 4
    assert tok.encode('hello') == [1, 0, 2, 2, 3] and tok.decode([1, 0, 2, 2, 3]) == 'hello'
    assert tok.decode(np.array([1, 0])) == 'he' and tok.encode('') == [] and tok.decode([]) == ''
    for bad in (lambda: CharTokenizer(''), lambda: CharTokenizer(3), lambda: tok.encode('z'), lambda: tok.decode([4])):
        with pytest.raises(ValueError):
            bad()


def test_next_token_pairs():
    x, y = next_token_pairs([0, 1, 2, 3, 4, 5], 3)
    assert x.tolist() == [[0, 1, 2], [1, 2, 3], [2, 3, 4]] and y.tolist() == [[1, 2, 3], [2, 3, 4], [3, 4, 5]]
    assert x.dtype == np.int64
    x, y = next_token_pairs(np.arange(6), 3, step = 2)
    assert x.tolist() == [[0, 1, 2], [2, 3, 4]] and y.tolist() == [[1, 2, 3], [3, 4, 5]]
    for args in (([0, 1, 2], 3), ([0, 1, 2, 3], 0), ([0, 1, 2, 3], 2, 0)):
        with pytest.raises(ValueError):
            next_token_pairs(*args)
