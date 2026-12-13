# -*- coding: utf-8 -*-
"""REFAC-007 AC-10: same numbers as before. The expected values in recorded_23a88c2.json were produced by
gen_recorded.py on the tree of commit 23a88c2 (floats as hex strings, so equality is bit-for-bit)."""

import json
import os

import numpy as np
import pytest

import a7common as common

DATA = os.path.join(common.HERE, 'recorded_23a88c2.json')

# models that contain a recurrent layer or a sigmoid (a7common.make_model: the LSTM model; the MLP is Dense relu, BatchNormalization,
# Dropout, Dense softmax and the CNN is Conv2D relu, Dropout, BatchNormalization, MaxPooling2D, Flatten, Dense softmax: neither
# has a recurrent layer or a sigmoid, and categorical_crossentropy does not use one) are compared within a tolerance
TOLERANT_KINDS = ('lstm',)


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
    the values recorded from 23a88c2. The MLP and the CNN (no recurrent layer, no sigmoid) are compared bit-for-bit. The
    LSTM model (a recurrent layer, sigmoid gates) is compared within 1e-9 relative plus 1e-9 absolute (REFAC-010 spec,
    section 7: the sigmoid and the order of the sums changed, which Adam steps amplify to rounding level)."""
    from ztlearn import backend as B
    expected = recorded()[kind][mode]
    common.set_mode(mode)
    B.seed(7)
    model = common.make_model(kind)
    stats = common.train(model, kind, 5)
    exact = kind not in TOLERANT_KINDS

    def same(got, want):
        got, want = np.asarray(got, dtype = np.float64), np.asarray(want, dtype = np.float64)
        if exact:
            return np.array_equal(got, want)
        return got.shape == want.shape and bool(np.all(np.abs(got - want) <= 1e-9 * np.abs(want) + 1e-9))

    assert same([float(l) for l, a in stats], [float.fromhex(h) for h in expected['losses']])
    assert same([float(a) for l, a in stats], [float.fromhex(h) for h in expected['accs']])
    params = list(model.parameters())
    assert [[p.name, list(p.value.shape)] for p in params] == [[n, s] for n, s, _ in expected['parameters']]
    for p, (name, shape, hexes) in zip(params, expected['parameters']):
        want = np.array([float.fromhex(h) for h in hexes], dtype = np.float64).reshape(shape)
        assert p.value.dtype == np.float64
        assert same(p.value, want), name
