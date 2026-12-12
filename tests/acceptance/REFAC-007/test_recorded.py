# -*- coding: utf-8 -*-
"""REFAC-007 AC-10: same numbers as before. The expected values in recorded_23a88c2.json were produced by
gen_recorded.py on the tree of commit 23a88c2 (floats as hex strings, so equality is bit-for-bit)."""

import json
import os

import numpy as np
import pytest

import a7common as common

DATA = os.path.join(common.HERE, 'recorded_23a88c2.json')


def recorded():
    with open(DATA) as f:
        return json.load(f)


def test_ac10_recorded_file_covers_both_modes_and_three_models():
    """AC-10: the data file has the MLP, CNN and LSTM models in manual and auto mode, 5 losses each."""
    data = recorded()
    assert sorted(data) == ['cnn', 'lstm', 'mlp']
    for kind in data:
        assert sorted(data[kind]) == ['auto', 'manual']
        for mode in data[kind]:
            assert len(data[kind][mode]['losses']) == 5 and len(data[kind][mode]['parameters']) >= 2


@pytest.mark.parametrize('mode', ['manual', 'auto'])
@pytest.mark.parametrize('kind', ['mlp', 'cnn', 'lstm'])
def test_ac10_training_gives_the_recorded_numbers(f64, kind, mode):
    """AC-10: float64, B.seed(7), 5 train_on_batch calls with adam: the losses, accuracies and the final parameters equal
    bit-for-bit the values recorded from 23a88c2."""
    from ztlearn import backend as B
    expected = recorded()[kind][mode]
    common.set_mode(mode)
    B.seed(7)
    model = common.make_model(kind)
    stats = common.train(model, kind, 5)

    assert [float(l) for l, a in stats] == [float.fromhex(h) for h in expected['losses']]
    assert [float(a) for l, a in stats] == [float.fromhex(h) for h in expected['accs']]
    params = list(model.parameters())
    assert [[p.name, list(p.value.shape)] for p in params] == [[n, s] for n, s, _ in expected['parameters']]
    for p, (name, shape, hexes) in zip(params, expected['parameters']):
        want = np.array([float.fromhex(h) for h in hexes], dtype = np.float64).reshape(shape)
        assert p.value.dtype == np.float64
        assert np.array_equal(p.value, want), name
