# -*- coding: utf-8 -*-
"""FEAT-004 AC-15: the 15 earlier objective names give bit-identical forward, backward and accuracy results to the values stored from commit
30df9ec (objectives_30df9ec.json, made by gen_stored.py from a git archive of that commit), for 2-D inputs and, where defined, 3-D inputs,
in float32 and float64, numpy backend, manual mode."""

import json
import os

import numpy as np
import pytest

import f4common as common


def stored():
    with open(os.path.join(common.HERE, 'objectives_30df9ec.json')) as f:
        return json.load(f)


KEYS = sorted(stored())


def test_ac15_the_stored_file_covers_every_name_shape_and_dtype():
    """AC-15 (data): 15 names x 2-D x two dtypes + 12 names x 3-D x two dtypes = 54 stored cases, each with forward, backward and accuracy and no recorded error."""
    data = stored()
    assert len(data) == 54
    for name in common.OLD_OBJECTIVES:
        for dtype in common.DTYPES:
            assert '{}/2d/{}'.format(name, dtype) in data
            assert ('{}/3d/{}'.format(name, dtype) in data) == (name in common.OLD_3D)
    for key, rec in data.items():
        assert sorted(rec) == ['accuracy', 'backward', 'forward'], key
        assert all('error' not in v for v in rec.values()), key


@pytest.mark.parametrize('key', KEYS)
def test_ac15_results_are_bit_identical_to_the_values_stored_at_30df9ec(key):
    """AC-15: forward, backward and accuracy of each earlier name (shape and dtype in the key) equal the stored results bit for bit: same dtype, shape, Python/numpy type name and bits."""
    want = stored()[key]
    got  = common.old_objective_records()[key]
    assert sorted(got) == sorted(want)
    for method in ('forward', 'backward', 'accuracy'):
        w, g = want[method], got[method]
        assert g.get('error') == w.get('error'), (key, method)
        if 'error' in w:
            continue
        assert (g['type'], g['dtype'], g['shape']) == (w['type'], w['dtype'], w['shape']), (key, method, g['type'], w['type'])
        assert common.decode(g).tobytes() == common.decode(w).tobytes(), (key, method)


def test_ac15_the_new_objective_is_not_among_the_stored_names():
    """AC-15 (control): the stored names are exactly the 15 earlier names (the records come from a commit without the new objective)."""
    names = {k.split('/')[0] for k in stored()}
    assert names == set(common.OLD_OBJECTIVES)
