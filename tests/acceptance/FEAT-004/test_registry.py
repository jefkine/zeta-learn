# -*- coding: utf-8 -*-
"""FEAT-004 AC-01: the objective registry and ObjectiveFunction.label_dtype."""

import inspect

import pytest

import f4common as common


def registry():
    from ztlearn.objectives import ObjectiveFunction
    return ObjectiveFunction._functions


def test_ac01_new_names_are_in_the_registry_with_the_class():
    """AC-01: sparse_categorical_crossentropy and scce are in ObjectiveFunction._functions, both for the class SparseCategoricalCrossEntropy of ztlearn.objectives."""
    from ztlearn import objectives
    r = registry()
    for name in common.NEW_NAMES:
        assert name in r, name
        assert r[name] is objectives.SparseCategoricalCrossEntropy, name
    assert objectives.SparseCategoricalCrossEntropy.__name__ == 'SparseCategoricalCrossEntropy'


def test_ac01_the_fifteen_earlier_names_keep_their_classes():
    """AC-01: the 15 earlier names are still there with the classes they had, and the registry holds exactly them and the two new names."""
    r = registry()
    for name, class_name in common.OLD_OBJECTIVES.items():
        assert name in r, name
        assert r[name].__name__ == class_name, (name, r[name])
    assert set(r) == set(common.OLD_OBJECTIVES) | set(common.NEW_NAMES)
    assert len(common.OLD_OBJECTIVES) == 15


@pytest.mark.parametrize('name', common.NEW_NAMES)
def test_ac01_name_of_the_objective_object(name):
    """AC-01 / section 4: ObjectiveFunction(name).name is 'SparseCategoricalCrossEntropy' and objective_name of the class instance too."""
    obj = common.objective(name)
    assert obj.name == 'SparseCategoricalCrossEntropy'
    assert obj.objective_func.objective_name == 'SparseCategoricalCrossEntropy'


@pytest.mark.parametrize('name', common.NEW_NAMES)
def test_ac01_label_dtype_of_the_new_names_is_int64(name):
    """AC-01 / section 4: ObjectiveFunction(name).label_dtype is the string 'int64', and so is the class attribute."""
    from ztlearn.objectives import SparseCategoricalCrossEntropy
    assert common.objective(name).label_dtype == 'int64'
    assert SparseCategoricalCrossEntropy.label_dtype == 'int64'


@pytest.mark.parametrize('name', sorted(common.OLD_OBJECTIVES))
def test_ac01_label_dtype_of_each_earlier_name_is_none(name):
    """AC-01 / section 4: ObjectiveFunction(name).label_dtype is None for each of the 15 earlier names."""
    assert common.objective(name).label_dtype is None


def test_ac01_the_class_follows_the_existing_pattern():
    """AC-01 / section 4: loss(self, predictions, targets, np_type), derivative(self, predictions, targets, np_type), accuracy(self, predictions, targets)."""
    from ztlearn.objectives import SparseCategoricalCrossEntropy as cls
    assert list(inspect.signature(cls.loss).parameters) == ['self', 'predictions', 'targets', 'np_type']
    assert list(inspect.signature(cls.derivative).parameters) == ['self', 'predictions', 'targets', 'np_type']
    assert list(inspect.signature(cls.accuracy).parameters) == ['self', 'predictions', 'targets']
    assert isinstance(inspect.getattr_static(cls, 'objective_name'), property)


def test_ac01_the_objective_function_methods_keep_their_signatures():
    """AC-01 / FR-08: forward and backward of ObjectiveFunction still take (predictions, targets, np_type = 'float32'); accuracy takes (predictions, targets)."""
    from ztlearn.objectives import ObjectiveFunction
    assert list(inspect.signature(ObjectiveFunction.forward).parameters) == ['self', 'predictions', 'targets', 'np_type']
    assert list(inspect.signature(ObjectiveFunction.backward).parameters) == ['self', 'predictions', 'targets', 'np_type']
    assert list(inspect.signature(ObjectiveFunction.accuracy).parameters) == ['self', 'predictions', 'targets']


def test_ac01_an_unknown_name_raises_and_the_message_lists_the_new_names():
    """Section 9: an unknown objective name raises as before (an Exception) and its message lists the new names and the earlier ones."""
    from ztlearn.objectives import ObjectiveFunction
    with pytest.raises(Exception) as info:
        ObjectiveFunction('no_such_loss')
    message = str(info.value)
    for name in list(common.NEW_NAMES) + list(common.OLD_OBJECTIVES):
        assert name in message, name


@pytest.mark.parametrize('name', common.NEW_NAMES)
def test_ac01_the_names_work_in_compile(name):
    """FR-01: compile(loss = name) accepts both names and stores an objective of that class."""
    model = common.dense_model(loss = name)
    assert model.loss == name
    assert model.objective.name == 'SparseCategoricalCrossEntropy'
