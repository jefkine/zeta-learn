# -*- coding: utf-8 -*-

import numpy as np
import pytest

pytest.importorskip('torch')

from ztlearn import backend as B
from ztlearn.dl.models import GPT
from ztlearn.optimizers import register_opt


@pytest.fixture
def torch_backend():
    previous = B.get_backend()
    B.set_backend('torch')
    yield
    B.set_backend(previous)


def test_gpt_with_experts_trains_and_generates_on_torch(torch_backend):
    B.seed(1)
    model = GPT(6, 5, 8, 1, 2, units = 8, num_experts = 3, expert_top_k = 2)
    model.compile(optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
    x = np.tile(np.arange(5), (16, 1)) % 6
    y = (x + 1) % 6
    stats = model.fit(x, y, batch_size = 8, epochs = 3)
    assert stats['train_loss'][-1] < stats['train_loss'][0]
    out = model.generate(np.array([0, 1]), 3, temperature = 0)
    assert out.shape == (5,)
    assert model.num_experts == 3 and model.expert_top_k == 2
