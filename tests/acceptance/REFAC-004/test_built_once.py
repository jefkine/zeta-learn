# -*- coding: utf-8 -*-
"""REFAC-004 acceptance tests: objects built once (AC-20, AC-21)."""

import inspect

import numpy as np
import pytest

import r4common as common


def counted_classes():
    from ztlearn.activations import ActivationFunction
    from ztlearn.objectives import ObjectiveFunction
    from ztlearn.initializers import InitializeWeights
    from ztlearn.regularizers import RegularizationFunction
    from ztlearn.decayers import DecayFunction
    return [ActivationFunction, ObjectiveFunction, InitializeWeights, RegularizationFunction, DecayFunction]


@pytest.fixture
def constructions():
    """ counts the constructor calls of the five classes of section 4.4; counting starts at reset() """
    counts, originals, state = {}, {}, {'on': False}
    classes = counted_classes()

    for cls in classes:
        counts[cls.__name__] = 0
        originals[cls] = cls.__init__

        def make(cls = cls, original = cls.__init__):
            def counting_init(self, *args, **kwargs):
                if state['on']:
                    counts[cls.__name__] += 1
                return original(self, *args, **kwargs)
            counting_init.__signature__ = inspect.signature(original)
            return counting_init
        cls.__init__ = make()

    class Counter(object):
        def reset(self):
            for key in counts:
                counts[key] = 0
            state['on'] = True

        def stop(self):
            state['on'] = False

        @property
        def counts(self):
            return dict(counts)

        @property
        def total(self):
            return sum(counts.values())

    try:
        yield Counter()
    finally:
        for cls, original in originals.items():
            cls.__init__ = original


def test_ac20_the_counter_counts(constructions):
    """Guard: constructing each of the five classes is seen by the counter (so a zero cannot be a broken counter)."""
    from ztlearn.activations import ActivationFunction
    from ztlearn.objectives import ObjectiveFunction
    from ztlearn.initializers import InitializeWeights
    from ztlearn.regularizers import RegularizationFunction
    from ztlearn.decayers import DecayFunction
    constructions.reset()
    ActivationFunction('relu')
    ObjectiveFunction('mse')
    InitializeWeights('he_normal')
    RegularizationFunction('ridge', 0.1)
    DecayFunction(0.1, 'inverse', 1e-3, 3, 0.0, float('inf'))
    assert constructions.counts == {'ActivationFunction': 1, 'ObjectiveFunction': 1, 'InitializeWeights': 1,
                                    'RegularizationFunction': 1, 'DecayFunction': 1}


@pytest.mark.parametrize('kind', common.MODEL_KINDS)
def test_ac20_no_construction_per_batch(float32_mode, constructions, kind):
    """AC-20: with decay on, after one warm batch, train_on_batch x3 (epoch_num 1, 2, 3), test_on_batch and
    predict construct none of ActivationFunction, ObjectiveFunction, InitializeWeights,
    RegularizationFunction, DecayFunction."""
    from ztlearn.dl.models import Sequential
    from ztlearn.dl.layers import Dense, Dropout, BatchNormalization
    from ztlearn.optimizers import register_opt

    if kind == 'mlp':
        # the MLP of AC-06, with a regularized layer when Dense accepts a regularizer
        extra = {name: 'ridge' for name in ('regularizer', 'kernel_regularizer', 'regularization') if name in inspect.signature(Dense.__init__).parameters}
        model = Sequential(init_method = 'he_uniform')
        model.add(Dense(8, activation = 'relu', input_shape = (6,), **extra))
        model.add(BatchNormalization())
        model.add(Dropout(0.2))
        model.add(Dense(3, activation = 'softmax'))
    else:
        model = common.MAKERS[kind]()
    model.compile(loss = 'categorical_crossentropy',
                  optimizer = register_opt(optimizer_name = 'adam', lr = 0.01, decay_lr = True, decay_rate = 1e-3))
    x, y = common.make_data(kind)

    model.train_on_batch(x, y, epoch_num = 0, batch_num = 1, batch_size = len(x))      # the warm batch
    constructions.reset()
    for epoch in (1, 2, 3):
        model.train_on_batch(x, y, epoch_num = epoch, batch_num = epoch + 1, batch_size = len(x))
    model.test_on_batch(x, y)
    model.predict(x)
    constructions.stop()
    assert constructions.total == 0, constructions.counts


def test_ac20_no_construction_for_a_larger_epoch_number(float32_mode, constructions):
    """AC-20: whatever the epoch_num (here 50 and 7), no construction after the warm batch."""
    from ztlearn.optimizers import register_opt
    model = common.make_mlp()
    model.compile(loss = 'categorical_crossentropy',
                  optimizer = register_opt(optimizer_name = 'sgd_momentum', lr = 0.01, decay_lr = True, decay_rate = 1e-3))
    x, y = common.make_data('mlp')
    model.train_on_batch(x, y, epoch_num = 0)
    constructions.reset()
    model.train_on_batch(x, y, epoch_num = 50)
    model.train_on_batch(x, y, epoch_num = 7)
    constructions.stop()
    assert constructions.total == 0, constructions.counts


# ------------------------------------------------------------------ AC-21

def estimator_cases():
    from ztlearn.ml.regression import LinearRegression, LogisticRegression
    from ztlearn.ml.classification import Perceptron
    from ztlearn.optimizers import register_opt
    rng = np.random.RandomState(0)
    x   = rng.randn(30, 3)
    yr  = x @ np.array([1.0, -2.0, 0.5])
    yc  = (x[:, 0] > 0).astype(np.float64)
    opt = lambda: register_opt(optimizer_name = 'adam', lr = 0.05, decay_lr = True, decay_rate = 1e-3)
    return {
        'LinearRegression'   : (lambda e: LinearRegression(epochs = e, optimizer = opt()), x, yr),
        'LogisticRegression' : (lambda e: LogisticRegression(epochs = e, optimizer = opt()), x, yc),
        'Perceptron'         : (lambda e: Perceptron(epochs = e, optimizer = opt()), x, np.eye(2)[yc.astype(int)]),
    }


@pytest.mark.parametrize('case', ['LinearRegression', 'LogisticRegression', 'Perceptron'])
def test_ac21_constructions_in_fit_do_not_depend_on_the_epoch_count(float32_mode, constructions, case):
    """AC-21: the number of constructions of the five classes during fit is the same for 5 epochs and for 50."""
    factory, x, y = estimator_cases()[case]
    totals = {}
    for epochs in (5, 50):
        model = factory(epochs)
        constructions.reset()
        model.fit(x, y)
        constructions.stop()
        totals[epochs] = constructions.counts
    assert totals[5] == totals[50], totals
