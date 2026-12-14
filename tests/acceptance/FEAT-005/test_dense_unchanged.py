# -*- coding: utf-8 -*-
"""FEAT-005 AC-03: Dense on 2-D input is unchanged. Forward output, input gradient, both parameter gradients and the weights after
three training steps of a small model are bit-identical to the values stored from commit 699b9b8 (gen_stored.py), per backend and mode.

Torch values: the generator was run several times, with 1, 3 and 16 threads, and gave byte-identical files, so bit-identity is required
on torch as well (stored per backend and mode)."""

import json
import os

import numpy as np
import pytest

import f5common as common

CASE_IDS = [c[0] for c in common.DENSE_CASES]


def stored():
    with open(os.path.join(common.HERE, 'dense_699b9b8.json')) as f:
        return json.load(f)


def current(backend_name, mode):
    common.need(backend_name)
    return common.dense_records([(backend_name, mode)])


def same(got, ref):
    return got.dtype == ref.dtype and got.shape == ref.shape and np.array_equal(got, ref)


def test_ac03_the_stored_file_has_every_record():
    """AC-03 (data): the stored file has, for each of the four configurations, 5 layer records and 2 training records (28 in all), and the shapes and dtypes the cases name."""
    data = stored()
    assert len(data) == 28
    for tag in common.CONFIG_IDS:
        for cid, dtype, n, din, units in common.DENSE_CASES:
            rec = data['{}/{}'.format(tag, cid)]
            assert common.decode(rec['y']).shape == (n, units) and common.decode(rec['y']).dtype == np.dtype(dtype)
            assert common.decode(rec['dx']).shape == (n, din)
            assert common.decode(rec['w']).shape == (din, units) and common.decode(rec['b']).shape == (1, units)
        for dtype in common.DTYPES:
            rec = data['{}/train-{}'.format(tag, dtype)]
            assert sorted(rec['params']) == ['dense_1/bias', 'dense_1/weights', 'dense_2/bias', 'dense_2/weights'] and len(rec['loss']) == 3


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('case', CASE_IDS)
def test_ac03_forward_backward_and_parameter_gradients_are_bit_identical(backend_name, mode, case):
    """AC-03: forward output, input gradient, weights.grad and bias.grad of a 2-D Dense (float32 and float64, batches of 1, 5 and 32) are bit-identical to the values stored at 699b9b8, in manual and auto mode on numpy and on torch."""
    rec  = current(backend_name, mode)['{}-{}/{}'.format(backend_name, mode, case)]
    want = stored()['{}-{}/{}'.format(backend_name, mode, case)]
    for key in ('y', 'dx', 'w', 'b'):
        assert same(common.decode(rec[key]), common.decode(want[key])), '{} {} differs from 699b9b8'.format(case, key)


@pytest.mark.parametrize('backend_name, mode', common.CONFIGS, ids = common.CONFIG_IDS)
@pytest.mark.parametrize('dtype', common.DTYPES)
def test_ac03_weights_after_three_training_steps_are_bit_identical(backend_name, mode, dtype):
    """AC-03: the parameters and losses of Dense(8, relu) + Dense(3, softmax) after three train_on_batch steps (seeded weights and data, adam) are bit-identical to the values stored at 699b9b8, in each configuration."""
    key  = '{}-{}/train-{}'.format(backend_name, mode, dtype)
    rec  = current(backend_name, mode)[key]
    want = stored()[key]
    assert sorted(rec['params']) == sorted(want['params'])
    for name in want['params']:
        assert same(common.decode(rec['params'][name]), common.decode(want['params'][name])), name
    assert rec['loss'] == want['loss']


def test_ac03_the_comparison_detects_a_one_ulp_change_and_a_dtype_change():
    """AC-03 (control of the comparison): a decoded record that differs by one unit in the last place, or in dtype, is not the same."""
    ref = common.decode(stored()['numpy-manual/f64-5x4x3']['y'])
    bumped = ref.copy()
    bumped.flat[0] = np.nextafter(bumped.flat[0], np.inf)
    assert same(ref, ref.copy()) and not same(bumped, ref) and not same(ref.astype(np.float32), ref)
