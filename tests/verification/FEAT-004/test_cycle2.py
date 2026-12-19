# -*- coding: utf-8 -*-
"""Verifier cycle-2 gap tests for FEAT-004: V-02 diff scope, torch agreement, trainer dtype."""
import math
import subprocess

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.objectives import ObjectiveFunction
from ztlearn.dl.layers import Dense
from ztlearn.dl.models import Sequential
from ztlearn.optimizers import register_opt

ROOT = subprocess.run(['git', 'rev-parse', '--show-toplevel'], capture_output = True, text = True).stdout.strip()


def git(*args):
    return subprocess.run(['git', '-C', ROOT] + list(args), capture_output = True, text = True).stdout


@pytest.fixture(autouse = True)
def restore():
    B.set_backend('numpy'); B.set_floatx('float64'); B.set_differentiation('manual')
    yield
    B.set_backend('numpy'); B.set_floatx('float32'); B.set_differentiation('manual')


def test_objectives_trainer_only_expected_lines_removed():
    # the diff is bounded to the FEAT-004 delivery (30df9ec..699b9b8): later tasks changed trainer.py on purpose (edited with the human's approval, 2026-12-19)
    removed = [l for l in git('diff', '30df9ec', '699b9b8', '-U0', '--', 'ztlearn/objectives.py', 'ztlearn/dl/models/trainer.py').splitlines()
               if l.startswith('-') and not l.startswith('---')]
    assert len(removed) == 3
    assert sum('B.floatx())' in l and 'label' in l for l in removed) == 2
    assert any("'categorical_crossentropy'" in l and 'CategoricalCrossEntropy' in l for l in removed)


def test_no_whitespace_only_changes_in_objectives():
    assert git('diff', '30df9ec', '--ignore-all-space', '--stat', '--', 'ztlearn/objectives.py') != ''
    a = git('diff', '30df9ec', '--numstat', '--', 'ztlearn/objectives.py').split()
    b = git('diff', '30df9ec', '-w', '--numstat', '--', 'ztlearn/objectives.py').split()
    assert a[:2] == b[:2]


def test_changed_tracked_files_within_scope():
    names = git('diff', '30df9ec', '--name-only').split()
    allowed = {'docs/source/ztlearn.rst', 'ztlearn/objectives.py', 'ztlearn/dl/models/trainer.py',
               'tests/unit/test_objective_gradients.py', 'tests/acceptance/REFAC-004/test_float_type.py',
               'tests/acceptance/REFAC-006/test_components.py', 'tests/acceptance/REFAC-008/test_components.py'}
    extra = [n for n in names if n not in allowed and not n.startswith('docs/specifications/') ]
    assert extra == []
    others = [n for n in names if n.startswith('docs/specifications/')]
    assert sorted(others) == ['docs/specifications/REFAC-004.lock', 'docs/specifications/REFAC-006.lock', 'docs/specifications/REFAC-008.lock']


def test_unit_gradient_test_changes_are_additions_plus_one_comma():
    d = [l for l in git('diff', '30df9ec', '-U0', '--', 'tests/unit/test_objective_gradients.py').splitlines()
         if l.startswith('-') and not l.startswith('---')]
    assert d == ["-    'HuberLoss'               : huber_pair"]


def ref(z, y):
    z = np.asarray(z, dtype = np.float64); t = 0.0
    for row, lab in zip(z.reshape(-1, z.shape[-1]), np.asarray(y).reshape(-1)):
        m = max(row); t -= row[int(lab)] - (m + math.log(sum(math.exp(v - m) for v in row)))
    return t / z.shape[0]


def test_torch_matches_reference_extreme_and_trainer_label_dtype():
    torch = pytest.importorskip('torch')
    B.set_backend('torch'); B.set_floatx('float64')
    z = np.array([[[1000., -1000., 0.], [3., 2., 1.]], [[-5., 7., 7.], [0., 0., 0.]]])
    y = np.array([[1, 0], [2, 1]])
    o = ObjectiveFunction('scce')
    assert abs(float(o.forward(B.asarray(z), y)) - ref(z, y)) < 1e-9 * 2000
    g = B.to_numpy(o.backward(B.asarray(z), y.tolist()))
    assert np.all(np.isfinite(g)) and abs(g.sum(axis = -1)).max() < 1e-12
    assert o.accuracy(B.asarray(z), B.asarray(y)) == pytest.approx(0.25)
    for bad in ([[0, 3], [0, 0]], [[-1, 0], [0, 0]]):
        with pytest.raises(IndexError):
            o.forward(B.asarray(z), bad)
    seen = []
    m = Sequential(init_method = 'he_uniform')
    m.add(Dense(3, input_shape = (4,)))
    m.compile(loss = 'scce', optimizer = register_opt(optimizer_name = 'sgd', lr = 0.1))
    orig = ObjectiveFunction.forward
    def spy(self, p, t, np_type = 'float32'):
        seen.append(str(t.dtype)); return orig(self, p, t, np_type)
    ObjectiveFunction.forward = spy
    try:
        m.train_on_batch(np.random.RandomState(0).randn(5, 4), np.array([0., 1., 2., 0., 1.]))
        m.test_on_batch(np.random.RandomState(0).randn(5, 4), [0, 1, 2, 0, 1])
    finally:
        ObjectiveFunction.forward = orig
    assert seen and all(s == 'torch.int64' for s in seen)
