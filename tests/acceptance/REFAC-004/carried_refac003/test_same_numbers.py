# -*- coding: utf-8 -*-
"""REFAC-003 AC-17: same numbers as before the task.

Carried into REFAC-004: the tests that compared with numbers recorded at cd5a1c6 are dropped (S4,
see CARRIED.md); only the literal split pinned by the unit suite remains."""

import numpy as np


def test_ac17_split_matches_the_value_pinned_by_the_unit_suite():
    """AC-17: the literal split of tests/unit/test_slice_c_seeds.py (a value from before REFAC-002)."""
    from ztlearn.utils import train_test_split
    x = np.arange(10).reshape(10, 1)
    x_train, x_test, y_train, _ = train_test_split(x, np.arange(10), test_size = 0.3, random_seed = 5)
    assert x_train[:, 0].tolist() == [9, 5, 2, 4, 7, 1, 0]
    assert x_test[:, 0].tolist() == [8, 6, 3]
