# -*- coding: utf-8 -*-

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.dl.models import GPT
from ztlearn.dl.layers import TransformerBlock, MixtureOfExperts


def small(**kwargs):
    sizes = dict(vocab_size = 7, max_length = 6, embedding_dim = 8, num_layers = 2, num_heads = 2)
    sizes.update(kwargs)
    B.seed(3)
    return GPT(**sizes)


def blocks(model):
    return [layer for layer in model.layers if isinstance(layer, TransformerBlock)]


def test_default_has_no_experts():
    model = small()
    assert model.num_experts is None and model.expert_top_k is None
    assert not any('expert' in parameter.name for parameter in model.parameters())


def test_each_block_gets_its_own_mixture_with_the_settings():
    model = small(units = 4, activation = 'relu', num_experts = 3, expert_top_k = 2)
    assert model.num_experts == 3 and model.expert_top_k == 2
    mixtures = [block.feed_forward for block in blocks(model)]
    assert len(mixtures) == 2 and mixtures[0] is not mixtures[1]
    assert all(isinstance(mixture, MixtureOfExperts) and mixture.num_experts == 3 and mixture.top_k == 2 for mixture in mixtures)
    names = [parameter.name for parameter in model.parameters()]
    assert any(name.endswith('/feed_forward/gate/weights') for name in names)
    assert any(name.endswith('/feed_forward/expert_0/hidden/weights') for name in names)


def test_numpy_integers_are_stored_as_int():
    model = small(num_experts = np.int64(2), expert_top_k = np.int32(1))
    assert type(model.num_experts) is int and type(model.expert_top_k) is int


def test_forward_shape_and_top_k_gate_weights():
    model = small(num_experts = 4, expert_top_k = 2)
    out   = model.forward(B.asarray(np.array([[1, 2, 3], [4, 5, 6]])), training = False)
    assert B.shape(out) == (2, 3, 7)
    gates = B.to_numpy(blocks(model)[0].feed_forward.gate_weights)
    assert ((gates != 0).sum(axis = -1) == 2).all()


def test_one_expert_works():
    model = small(num_experts = 1, expert_top_k = 1)
    assert B.shape(model.forward(B.asarray(np.array([[1, 2]])), training = False)) == (1, 2, 7)


@pytest.mark.parametrize('arguments, word', [
    ({'num_experts': 0},                       'num_experts'),
    ({'num_experts': -2},                      'num_experts'),
    ({'num_experts': True},                    'num_experts'),
    ({'num_experts': 2.0},                     'num_experts'),
    ({'num_experts': '2'},                     'num_experts'),
    ({'num_experts': 2, 'expert_top_k': 0},    'expert_top_k'),
    ({'num_experts': 2, 'expert_top_k': True}, 'expert_top_k'),
    ({'num_experts': 2, 'expert_top_k': 3},    'expert_top_k'),
    ({'expert_top_k': 1},                      'expert_top_k'),
])
def test_bad_expert_arguments_name_the_argument(arguments, word):
    with pytest.raises(ValueError, match = word):
        small(**arguments)
