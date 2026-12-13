# -*- coding: utf-8 -*-
"""FEAT-001 AC-14: models without composite layers behave exactly as before. The reference values in recorded_1682a61.json
were recorded from the unchanged tree of commit 1682a61 by gen_recorded.py (run twice, identical output). Both modes, numpy
backend, float64; losses, accuracies and parameters are compared bit-for-bit."""

import json
import os
import tempfile

import numpy as np
import pytest

import f1common as common
import gen_recorded as gen

with open(os.path.join(common.HERE, 'recorded_1682a61.json')) as _f:
    RECORDED = json.load(_f)


def test_ac14_the_recorded_file_covers_the_three_models():
    """AC-14 (data): the recorded file has the MLP, the CNN and the LSTM, each with 5 losses in both modes."""
    assert sorted(RECORDED) == ['cnn', 'lstm', 'mlp']
    for kind in RECORDED:
        for mode in ('manual', 'auto'):
            assert len(RECORDED[kind][mode]['losses']) == 5


@pytest.mark.parametrize('mode', ['manual', 'auto'])
@pytest.mark.parametrize('kind', gen.KINDS)
def test_ac14_losses_and_parameters_are_bit_for_bit_the_recorded_ones(kind, mode):
    """AC-14: 5 training steps of the flat model in the mode give losses, accuracies and parameters bit-for-bit equal to the values recorded from 1682a61."""
    record = RECORDED[kind][mode]
    model, stats = gen.run_kind(kind, mode)
    assert [float(l).hex() for l, a in stats] == record['losses']
    assert [float(a).hex() for l, a in stats] == record['accuracies']
    got = [[p.name, common.encode(common.to_np(p.value))] for p in model.parameters()]
    assert [n for n, v in got] == [n for n, v in record['values']]
    for (name, value), (_, ref) in zip(got, record['values']):
        assert value == ref, name


@pytest.mark.parametrize('kind', gen.KINDS)
def test_ac14_layer_and_parameter_names_and_order_are_the_recorded_ones(kind):
    """AC-14: top-level layer names, parameter names, shapes and their order equal the recorded ones; all_layers() of a flat model is the layer list."""
    common.setup('numpy', 'manual', 'float64', seed = 3)
    model = gen.flat_model(kind)
    assert [l.name for l in model.layers] == RECORDED[kind]['layers']
    assert [[p.name, list(p.value.shape)] for p in model.parameters()] == RECORDED[kind]['parameters']
    assert [l.name for l in model.all_layers()] == RECORDED[kind]['layers']


@pytest.mark.parametrize('kind', gen.KINDS)
def test_ac14_saved_weight_file_has_the_recorded_ordered_key_list(kind, tmp_path):
    """AC-14: the ordered key list of a weight file (optimizer = True, after the 5 steps) equals the recorded one."""
    model, stats = gen.run_kind(kind, 'manual')
    path = model.save_weights(str(tmp_path / 'w'), optimizer = True)
    with np.load(path, allow_pickle = False) as f:
        assert list(f.files) == RECORDED[kind]['files']
