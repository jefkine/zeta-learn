# -*- coding: utf-8 -*-
"""FEAT-017 AC-01: `fit` and `evaluate` have `log` as their last argument with default True; their other arguments and defaults are those of
ca25cee (signatures_ca25cee.json, made by gen_stored.py); train_on_batch, test_on_batch and predict are not changed; LogIfBusy is still exported;
the models that inherit fit and evaluate show the same signature."""

import inspect

import pytest

import f17common as common

OLD = common.stored('signatures_ca25cee.json')


def parameters(func):
    return [[p.name, p.kind.name, None if p.default is p.empty else repr(p.default)] for p in inspect.signature(func).parameters.values()]


@pytest.mark.parametrize('name', ['fit', 'evaluate'])
def test_ac01_log_is_the_last_argument_with_default_true(name):
    """AC-01: Trainer.<name> has the parameters of ca25cee and then `log`, positional-or-keyword, default True (the bool)."""
    from ztlearn.dl.models.trainer import Trainer
    got = parameters(getattr(Trainer, name))
    assert got[:-1] == OLD[name], got
    assert got[-1][:2] == ['log', 'POSITIONAL_OR_KEYWORD'], got[-1]
    assert got[-1][2] == 'True', got[-1]


@pytest.mark.parametrize('name', ['fit', 'evaluate'])
def test_ac01_the_other_arguments_and_their_defaults_are_those_of_ca25cee(name):
    """AC-01: removing `log` from the signature leaves the stored one, name by name, kind by kind and default by default (for fit: verbose = False is the last of them, shuffle_data = True before it)."""
    from ztlearn.dl.models.trainer import Trainer
    got = [p for p in parameters(getattr(Trainer, name)) if p[0] != 'log']
    assert got == OLD[name]


@pytest.mark.parametrize('name', ['train_on_batch', 'test_on_batch', 'predict'])
def test_ac01_the_other_trainer_methods_have_the_signature_of_ca25cee(name):
    """AC-01 / section 6: train_on_batch, test_on_batch and predict are not touched."""
    from ztlearn.dl.models.trainer import Trainer
    assert parameters(getattr(Trainer, name)) == OLD[name]


@pytest.mark.parametrize('name', ['fit', 'evaluate'])
def test_ac01_a_sequential_and_a_gpt_show_log_as_their_last_argument(name):
    """AC-01: the bound methods of a Sequential and of a GPT (they inherit fit and evaluate) end with `log` (default True) after the stored arguments, without self."""
    from ztlearn.dl.models import GPT, Sequential
    for model in (Sequential(), GPT(5, 4, 8, 1, 2)):
        got = parameters(getattr(model, name))
        assert got[:-1] == OLD[name][1:], got
        assert got[-1] == ['log', 'POSITIONAL_OR_KEYWORD', 'True'], got[-1]


def test_ac01_log_is_not_added_to_the_other_methods():
    """AC-01: no other Trainer method gained a `log` parameter."""
    from ztlearn.dl.models.trainer import Trainer
    for name in ('train_on_batch', 'test_on_batch', 'predict'):
        assert 'log' not in [p[0] for p in parameters(getattr(Trainer, name))]


def test_ac01_the_decorator_is_still_exported_from_utils():
    """AC-01 / section 6: LogIfBusy is a general decorator still exported by ztlearn.utils."""
    from ztlearn import utils
    assert hasattr(utils, 'LogIfBusy') and callable(utils.LogIfBusy)
