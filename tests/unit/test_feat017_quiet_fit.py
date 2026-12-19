# -*- coding: utf-8 -*-

import numpy as np
import pytest

from ztlearn import backend as B
from ztlearn.dl.layers import Dense
from ztlearn.dl.models import Sequential
from ztlearn.optimizers import register_opt
from ztlearn.utils import LogIfBusy


def small_model():
    B.seed(3)
    model = Sequential()
    model.add(Dense(4, activation = 'relu', input_shape = (3,)))
    model.add(Dense(2, activation = 'softmax'))
    model.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = 'sgd', lr = 0.01))
    return model


def data():
    x = np.arange(24, dtype = 'float64').reshape(8, 3) / 24
    y = np.eye(2)[np.arange(8) % 2]
    return x, y


def test_fit_log_false_prints_nothing_and_matches_logged_stats(capfd):
    x, y   = data()
    quiet  = small_model().fit(x, y, 4, 2, shuffle_data = False, log = False)
    out, err = capfd.readouterr()
    assert out == '' and err == ''
    logged = small_model().fit(x, y, 4, 2, shuffle_data = False)
    out, _ = capfd.readouterr()
    assert 'START:' in out and 'TIMER: fit' in out
    assert quiet == logged


def test_evaluate_log_false_prints_nothing(capfd):
    x, y  = data()
    model = small_model()
    model.evaluate(x, y, 4, False, False, False)
    out, err = capfd.readouterr()
    assert out == '' and err == ''


@pytest.mark.parametrize('bad', [None, 0, 1, 0.0, 'no', []])
def test_non_bool_log_raises(bad, capfd):
    x, y = data()
    with pytest.raises(ValueError, match = 'log'):
        small_model().fit(x, y, 4, 1, log = bad)
    with pytest.raises(ValueError, match = 'log'):
        small_model().evaluate(x, y, log = bad)
    out, err = capfd.readouterr()
    assert 'START:' not in out and 'Computing' not in out


def test_verbose_with_log_false_raises():
    x, y = data()
    with pytest.raises(ValueError, match = 'verbose'):
        small_model().fit(x, y, 4, 1, verbose = True, log = False)


def test_decorator_reads_log_by_position_and_ignores_functions_without_it(capfd):
    @LogIfBusy
    def with_log(x, log = True):
        return x

    @LogIfBusy
    def plain(x):
        return x

    assert with_log(1, False) == 1 and with_log(1, log = False) == 1
    assert capfd.readouterr().out == ''
    assert plain(1) == 1
    assert 'START:' in capfd.readouterr().out
